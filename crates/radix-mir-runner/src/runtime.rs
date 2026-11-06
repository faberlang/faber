//! Runtime intrinsics, aggregate construction, and read projections for the MIR interpreter.
//! `lib.rs` owns frames, CFG stepping, result writes, and recovery. Specialized paths live in
//! `conversio.rs`, `tensor_lift.rs`, `cursor.rs`, and `sermo.rs`. Coordinate reads shared with fast
//! execution live in `runtime_fast_tensor_read.rs`. Public APIs in `lib.rs` require validated MIR;
//! analysis, lowering, and validation belong upstream.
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
//! back. Assert, panic, and asserted nil unwrap call `Host::abort`, which may panic or exit;
//! numeric kernels also retain direct-index assumptions and debug assertions.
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

use super::cursor::GeneratorCursor;
use super::dense::{DenseKind, DenseStorage, dense_kind_of_type};
use super::sermo::SermoView;
use super::tensor_edge::{
    BuiltinEdgePolicy, CustomEdgePolicyId, CustomEdgeValueError, TensorEdgeResolution,
    resolve_custom_value,
};
use super::value::{
    GradientStorage, LedgerValue, MapKey, MatrixValue, TensorEdgeOp, TensorInverseMap, TensorValue,
    Value, as_text_str, coordinate_fits, format_template_shaped, inverse_view_coordinate,
    round_float, uint_width_checked_add, values_equal, width_checked_add, window_bounds,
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
use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_CREA_INVALID_SHAPE, ERR_ELEMENT_COUNT_OVERFLOW,
    ERR_FORMA_ELEMENT_COUNT, ERR_FORMA_RESHAPE_COUNT, ERR_MATMUL_ARGUMENT_RANK,
    ERR_MATMUL_INNER_DIMENSION, ERR_MATMUL_RECEIVER_RANK, ERR_PONDE_INVALID_INDEX,
    tensor_dim_non_negative, tensor_flat_offset, tensor_shape_element_count,
};
use radix_runtime_contract::trap::text::{
    LIST_INDEX_OUT_OF_BOUNDS, MAP_MISSING_KEY, NUMERUS_OVERFLOW, TEXT_INDEX_OUT_OF_BOUNDS,
    list_window_outside, text_window_outside, window_inside,
};
use radix_types::{
    IndexExpr, IndexId, MirMathFunction, NumericWidth, Primitive, Type, TypeId, TypeTable,
};
use std::cell::RefCell;
use std::rc::Rc;

/// Choose whether a row kernel checks each backing-buffer read.
#[derive(Clone, Copy)]
enum RowSoftmaxAccess {
    /// Return an internal runner error for a missing cell.
    Safe,
    /// Index directly; the caller must establish the complete row lies in the buffer.
    Direct,
}

/// Normalize a row with max-subtracted exponentials. Safe reads return errors; Direct reads require
/// in-bounds cells. Nonfinite inputs may yield NaN; empty rows return empty vectors.
fn row_softmax(
    values: &[Value],
    base: usize,
    last_dim: usize,
    access: RowSoftmaxAccess,
    span: Span,
) -> Result<Vec<f64>, RunnerError> {
    let value_at = |index| match access {
        RowSoftmaxAccess::Safe => values
            .get(index)
            .ok_or_else(|| RunnerError::internal(span, "tensor softmax index out of bounds")),
        RowSoftmaxAccess::Direct => Ok(&values[index]),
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
    /// Assert/panic/nil-unwrap paths call `Host::abort`: `BufferHost` panics, `StdioHost` exits. Tensor
    /// helpers retain direct-index assumptions and debug assertions noted below.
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
                Ok(Value::Str(
                    format_template_shaped(
                        &template_text,
                        &args,
                        &widths,
                        &char_text,
                        &tuples,
                        &bits,
                        &intervals,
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
            MirIntrinsic::Atomic(op) => Err(RunnerError::unsupported(
                span,
                &format!("intrinsic Atomic({})", op.spelling()),
            )),
            MirIntrinsic::Assert => self.eval_assert(&call.args, span),
            MirIntrinsic::Panic => {
                // The abort message is observable output: a pending device fault comes first.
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
            MirIntrinsic::SermoOpen => self.eval_sermo_open(&call.args, span),
            MirIntrinsic::SermoSetOpener => self.eval_sermo_set_opener(&call.args, span),
            MirIntrinsic::Sermo(op) => self.eval_sermo_op(op, &call.args, call.return_ty, span),
            MirIntrinsic::Cede => self.eval_cede(&call.args, span),
            MirIntrinsic::CursorStream(stream) => self.eval_cursor_stream(stream, &call.args, span),
            MirIntrinsic::Gradient(op) => self.eval_gradient(*op, &call.args, span),
            MirIntrinsic::TypeCheck(op) => self.eval_type_check(op, &call.args, span),
            MirIntrinsic::TensorShapeCheck(check) => {
                self.eval_tensor_shape_check(check, &call.args, span)
            }
            MirIntrinsic::TensorShapeSize(expression) => {
                self.eval_tensor_shape_size(expression, &call.args, span)
            }
            MirIntrinsic::TensorLimes(policy) => self.tensor_limes(policy, &call.args, span),
            MirIntrinsic::TensorLift(op) => {
                self.eval_tensor_lift(*op, &call.args, call.return_ty, span)
            }
            MirIntrinsic::Pow => self.eval_float_pow(&call.args, span),
            MirIntrinsic::Scan(op) => self.eval_scan(op, &call.args, span),
            MirIntrinsic::FilumReduce(op)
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
            other => Err(RunnerError::unsupported(
                span,
                &format!("intrinsic {other:?}"),
            )),
        }
    }

    /// Render the route after tensor escape preparation, then open it through the conversation
    /// router.
    fn eval_sermo_open(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [route] = args else {
            return Err(RunnerError::internal(span, "sermo_open runtime arity"));
        };
        let route = self.eval_operand(route, span)?;
        let route = self.prepare_tensor_escape(route, span)?;
        let route = route.display(self.interner, self.field_order(), span)?;
        self.sermo_open(route, span)
    }

    /// Set a conversation opener, rejecting mismatched receivers and propagating router failures.
    fn eval_sermo_set_opener(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [sermo, opener] = args else {
            return Err(RunnerError::internal(
                span,
                "sermo_set_opener runtime arity",
            ));
        };
        let Value::Sermo(sermo) = self.eval_operand(sermo, span)? else {
            return Err(RunnerError::internal(
                span,
                "sermo_set_opener requires sermo handle",
            ));
        };
        let opener = self.eval_operand(opener, span)?;
        self.sermo_set_opener(&sermo, opener, span)?;
        Ok(Value::Unit)
    }

    /// Dispatch conversation operations to `sermo.rs`. Resource errors record state and return
    /// `Int(-1)` for paired accessors; cursor drains stay lazy, and finish maps to the status enum.
    fn eval_sermo_op(
        &mut self,
        op: &MirSermoOp,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let MirSermoOp::DrainCursor = op {
            let [cursor] = args else {
                return Err(RunnerError::internal(span, "sermo cursor drain arity"));
            };
            return match self.eval_operand(cursor, span)? {
                Value::Array(frames) => {
                    let frames = frames.borrow().clone();
                    Ok(Value::Array(Rc::new(RefCell::new(frames))))
                }
                // Keep the cursor lazy so producers run as the consumer requests frames.
                Value::Cursor(cursor) => Ok(Value::Cursor(cursor)),
                _ => Err(RunnerError::internal(
                    span,
                    "sermo cursor drain requires cursor carrier",
                )),
            };
        }
        let Some(receiver) = args.first() else {
            return Err(RunnerError::internal(
                span,
                "sermo operation requires receiver",
            ));
        };
        let Value::Sermo(sermo) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(
                span,
                "sermo operation receiver mismatch",
            ));
        };
        match op {
            MirSermoOp::ReleaseStorage => {
                // Storage release is intercepted by `eval_statement`; aliases in other slots stay
                // live.
                Ok(Value::Unit)
            }
            MirSermoOp::ResourceId => {
                let [_, expected] = args else {
                    return Err(RunnerError::internal(
                        span,
                        "sermo resource id runtime arity",
                    ));
                };
                let Value::Str(expected) = self.eval_operand(expected, span)? else {
                    return Err(RunnerError::internal(
                        span,
                        "sermo resource id kind is not text",
                    ));
                };
                match Self::sermo_resource_id(&sermo, &expected, span) {
                    Ok(id) => Ok(Value::Int(id)),
                    Err(error) => {
                        Self::sermo_set_resource_error(&sermo, error.message);
                        Ok(Value::Int(-1))
                    }
                }
            }
            MirSermoOp::ResourceIdFailed => Ok(Value::Bool(Self::sermo_resource_failed(&sermo))),
            MirSermoOp::ResourceIdError => {
                Ok(Value::Str(Self::sermo_take_resource_error(&sermo).into()))
            }
            MirSermoOp::ViewMeus => Ok(Value::Sermo(Rc::new(RefCell::new(
                sermo.borrow().with_view(SermoView::Meus),
            )))),
            MirSermoOp::ViewTuus => Ok(Value::Sermo(Rc::new(RefCell::new(
                sermo.borrow().with_view(SermoView::Tuus),
            )))),
            MirSermoOp::Send => Ok(Value::Unit),
            MirSermoOp::Flush => Self::sermo_flush(&sermo, span),
            MirSermoOp::Finish => {
                let terminal = self.sermo_finish(&sermo, span)?;
                let Type::Enum(status) = self.types.get(return_ty.semantic_id()) else {
                    return Err(RunnerError::internal(
                        span,
                        "sermo finish status type mismatch",
                    ));
                };
                let variant = self.status_variant(*status, &terminal, span)?;
                Ok(Value::EnumVariant(
                    variant,
                    Rc::new(RefCell::new(FxHashMap::default())),
                ))
            }
            MirSermoOp::Close => Ok(Value::Bool(self.sermo_close(&sermo))),
            MirSermoOp::CloseFailed => Ok(Value::Bool(Self::sermo_close_failed(&sermo))),
            MirSermoOp::CloseError => Ok(Value::Str(Self::sermo_take_close_error(&sermo).into())),
            MirSermoOp::Receive { frame, .. } => self.sermo_receive(*frame, &sermo, span),
            MirSermoOp::Cursor { frame, .. } => {
                Ok(Value::Cursor(GeneratorCursor::sermo(sermo, *frame)))
            }
            MirSermoOp::DrainCursor => {
                Err(RunnerError::internal(span, "nested cursor drain dispatch"))
            }
        }
    }

    /// Map done, error, or cancel to positions 4, 5, or 6 of the builtin status enum.
    fn status_variant(
        &self,
        status: radix_hir::DefId,
        terminal: &crate::sermo::SermoTerminal,
        span: Span,
    ) -> Result<radix_hir::DefId, RunnerError> {
        let position = match terminal {
            crate::sermo::SermoTerminal::Done => 4,
            crate::sermo::SermoTerminal::Error(_) => 5,
            crate::sermo::SermoTerminal::Cancel => 6,
        };
        self.status_variant_at(status, position, span)
    }

    /// Read a declaration-ordered context enum variant (`request` is position zero).
    ///
    /// # Errors
    ///
    /// Returns an internal error if the enum definition or position is absent.
    pub(crate) fn status_variant_at(
        &self,
        status: radix_hir::DefId,
        position: usize,
        span: Span,
    ) -> Result<radix_hir::DefId, RunnerError> {
        self.context
            .enum_variants
            .get(&status)
            .and_then(|variants| variants.get(position))
            .copied()
            .ok_or_else(|| RunnerError::internal(span, "status enum variants missing"))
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
            let mut arg_values = arg_values;
            return self.dispatch_kernel_call(func_id, &mut arg_values, span);
        }

        let mut frame = self.new_frame(func_id, MirBlockId(0));
        frame.is_generator = true;
        frame.eligibility = crate::eligibility::EligibilityPermission::default();
        for (local, arg) in param_locals.into_iter().zip(arg_values) {
            write_slot(&mut frame.locals, local.0 as usize, arg, span, "local")?;
        }
        let cursor = GeneratorCursor::new(frame);
        if stream.stepped {
            return Ok(Value::Cursor(cursor));
        }
        let items = self.cursor_collect(&cursor, span)?;
        Ok(Value::Array(Rc::new(RefCell::new(items))))
    }

    // GRADIENT HANDLES

    /// Dispatch runner-owned gradient storage operations without calling a native gradient ABI.
    fn eval_gradient(
        &mut self,
        op: MirGradientOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match op {
            MirGradientOp::Create => self.gradient_create(args, span),
            MirGradientOp::Accumulate => self.gradient_accumulate(args, span),
            MirGradientOp::Read => self.gradient_read(args, span),
            MirGradientOp::Zero => self.gradient_zero(args, span),
        }
    }

    /// Allocate float zeros from `[shape, rank, kind, ..]`; shape is a list or tensor shape and
    /// must match rank. Kind/trailing operands are not read. Count/handle overflow fails before
    /// insertion.
    fn gradient_create(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [shape_arg, rank_arg, _kind_arg, ..] = args else {
            return Err(RunnerError::internal(span, "gradient create arity"));
        };
        let shape_value = self.eval_operand(shape_arg, span)?;
        let rank = self.eval_operand(rank_arg, span)?.as_index(span)?;
        let shape = gradient_shape_dims(&shape_value, rank, span)?;
        let count = tensor_element_count(&shape, span)?;
        let id = self.next_gradient_handle;
        self.next_gradient_handle = self
            .next_gradient_handle
            .checked_add(1)
            .ok_or_else(|| RunnerError::internal(span, "gradient handle id overflow"))?;
        self.gradient_handles.insert(
            id,
            GradientStorage {
                data: vec![Value::Float(0.0); count],
                shape,
            },
        );
        Ok(Value::GradientHandle(id))
    }

    /// Add `[handle, data, shape, rank, scale]` into storage, requiring matching shape/length. Data
    /// is a list or logical tensor; scale is unread. Earlier cell updates survive later errors.
    fn gradient_accumulate(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [handle_arg, data_arg, shape_arg, rank_arg, _scale_arg] = args else {
            return Err(RunnerError::internal(span, "gradient accumulate arity"));
        };
        let handle = self.gradient_handle_id(handle_arg, span)?;
        let shape_value = self.eval_operand(shape_arg, span)?;
        let rank = self.eval_operand(rank_arg, span)?.as_index(span)?;
        let incoming_shape = gradient_shape_dims(&shape_value, rank, span)?;
        let incoming = self.eval_operand(data_arg, span)?;
        let stored_shape = self
            .gradient_handles
            .get(&handle)
            .ok_or_else(|| {
                RunnerError::internal(span, format!("gradient accumulate unknown handle {handle}"))
            })?
            .shape
            .clone();
        if incoming_shape != stored_shape {
            return Err(RunnerError::internal(
                span,
                format!(
                    "gradient accumulate shape mismatch {incoming_shape:?} vs stored {stored_shape:?}"
                ),
            ));
        }
        let values = match &incoming {
            Value::Tensor(tensor) => self.tensor_logical_values(tensor, span)?,
            Value::Array(items) => items.borrow().clone(),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "gradient accumulate data is not tensor storage",
                ));
            }
        };
        let storage = self.gradient_handles.get_mut(&handle).ok_or_else(|| {
            RunnerError::internal(span, format!("gradient accumulate unknown handle {handle}"))
        })?;
        accumulate_gradient_data(&mut storage.data, &values, span)?;
        Ok(Value::Unit)
    }

    /// Return a fresh tensor snapshot; unknown gradient IDs fail.
    fn gradient_read(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [handle_arg] = args else {
            return Err(RunnerError::internal(span, "gradient read arity"));
        };
        let handle = self.gradient_handle_id(handle_arg, span)?;
        let storage = self.gradient_handles.get(&handle).ok_or_else(|| {
            RunnerError::internal(span, format!("gradient read unknown handle {handle}"))
        })?;
        tensor_value(storage.data.clone(), storage.shape.clone(), span)
    }

    /// Reset a known gradient to float zero, preserving shape.
    fn gradient_zero(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [handle_arg] = args else {
            return Err(RunnerError::internal(span, "gradient zero arity"));
        };
        let handle = self.gradient_handle_id(handle_arg, span)?;
        let storage = self.gradient_handles.get_mut(&handle).ok_or_else(|| {
            RunnerError::internal(span, format!("gradient zero unknown handle {handle}"))
        })?;
        for slot in &mut storage.data {
            *slot = Value::Float(0.0);
        }
        Ok(Value::Unit)
    }

    /// Require a gradient carrier; operations separately check map membership.
    fn gradient_handle_id(&mut self, operand: &MirOperand, span: Span) -> Result<u64, RunnerError> {
        match self.eval_operand(operand, span)? {
            Value::GradientHandle(id) => Ok(id),
            other => Err(RunnerError::internal(
                span,
                format!("gradient operation requires opaque handle, got {other:?}"),
            )),
        }
    }

    // AGGREGATE CONSTRUCTION

    /// Build an aggregate for the statement executor's store. Fresh outer cells retain operand
    /// sharing; records preserve written display order and ledgers preserve insertion order.
    ///
    /// # Errors
    ///
    /// Rejects field/type/extent mismatches. Nonliteral vector/matrix extents are unsupported.
    /// Dense tensors accept only empty construction; sparse empties allocate dense zero backing.
    pub(crate) fn eval_construct(
        &mut self,
        aggregate: &MirAggregate,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match aggregate.kind {
            MirAggregateKind::Tuple => {
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                Ok(Value::Tuple(items))
            }
            MirAggregateKind::Array => {
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                let items = self.apply_element_display_width(items, aggregate.ty.semantic_id());
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            MirAggregateKind::Record => {
                let map = self.eval_named_fields(
                    &aggregate.fields,
                    span,
                    "record construct requires named fields",
                )?;
                // The field vector preserves written display order; the hash map cannot.
                let written: Rc<[Symbol]> = match &aggregate.fields {
                    MirAggregateFields::Named(fields) => {
                        fields.iter().map(|field| field.name).collect()
                    }
                    _ => Rc::from([]),
                };
                Ok(Value::Record(Rc::new(RefCell::new(map)), written))
            }
            MirAggregateKind::Map => {
                let MirAggregateFields::Keyed(entries) = &aggregate.fields else {
                    return Err(RunnerError::internal(
                        span,
                        "map construct requires keyed fields",
                    ));
                };
                // Ledger literals share the map aggregate kind; duplicate keys retain their first
                // position.
                if matches!(
                    self.types.get(aggregate.ty.semantic_id()),
                    Type::Ledger(_, _)
                ) {
                    let mut ledger = LedgerValue::new();
                    for entry in entries {
                        let key = self.eval_operand(&entry.key, span)?.to_key(span)?;
                        let value = self.eval_operand(&entry.value, span)?;
                        ledger.insert(key, value);
                    }
                    return Ok(Value::Ledger(Rc::new(RefCell::new(ledger))));
                }
                let mut map = FxHashMap::default();
                for entry in entries {
                    let key = self.eval_operand(&entry.key, span)?.to_key(span)?;
                    let value = self.eval_operand(&entry.value, span)?;
                    map.insert(key, value);
                }
                Ok(Value::Map(Rc::new(RefCell::new(map))))
            }
            MirAggregateKind::Set => {
                let mut set = handroll::FxHashSet::default();
                let items = self.eval_ordered_fields(&aggregate.fields, span)?;
                for item in items {
                    set.insert(item.to_key(span)?);
                }
                Ok(Value::Set(Rc::new(RefCell::new(set))))
            }
            MirAggregateKind::Tensor => {
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return Err(RunnerError::internal(
                        span,
                        "tensor construct requires ordered fields",
                    ));
                };
                if !items.is_empty() {
                    return Err(RunnerError::internal(
                        span,
                        "tensor construct supports only vacua",
                    ));
                }
                Ok(Value::Tensor(Rc::new(RefCell::new(TensorValue::empty()))))
            }
            MirAggregateKind::SparseTensor => {
                let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                    return Err(RunnerError::internal(
                        span,
                        "sparse tensor construct requires ordered fields",
                    ));
                };
                if !items.is_empty() {
                    return Err(RunnerError::internal(
                        span,
                        "sparse tensor construct supports only vacua",
                    ));
                }
                let Type::Sparsa(element, shape) = self.types.get(aggregate.ty.semantic_id())
                else {
                    return Err(RunnerError::internal(
                        span,
                        "sparse tensor construct type mismatch",
                    ));
                };
                let shape = literal_sparse_shape(self.types, *shape, span)?;
                let zero = sparse_zero_value(self.types, *element, span)?;
                let count = tensor_element_count(&shape, span)?;
                tensor_value_typed(self.types, vec![zero; count], Some(*element), shape, span)
            }
            MirAggregateKind::Interval { inclusive } => {
                let mut bounds = self.eval_ordered_fields(&aggregate.fields, span)?;
                let step = if bounds.len() == 3 {
                    bounds.pop()
                } else {
                    None
                };
                let [start, end] = bounds.try_into().map_err(|_| {
                    RunnerError::internal(span, "interval construct requires two bounds")
                })?;
                // Only an explicit positive step permits descending bounds.
                let stepped = step.is_some();
                let step = interval_step(step.as_ref(), span)?;
                if !stepped && interval_bounds_reversed(&start, &end) {
                    return Err(RunnerError::internal(
                        span,
                        "interval bounds must be monotonic (start ≤ end)",
                    ));
                }
                let mut interval = interval_value(start, end, inclusive);
                if stepped && let Value::Tuple(parts) = &mut interval {
                    parts.push(Value::Int(step));
                }
                Ok(interval)
            }
            MirAggregateKind::Vector => {
                let Type::Vector(_, width) = self.types.get(aggregate.ty.semantic_id()) else {
                    return Err(RunnerError::internal(
                        span,
                        "vector construct type mismatch",
                    ));
                };
                let Some(width) = radix_mir::vector_width::literal_vector_width(*width, self.types)
                else {
                    return Err(RunnerError::unsupported(
                        span,
                        "vector construct non-literal width",
                    ));
                };
                let values = self.eval_ordered_fields(&aggregate.fields, span)?;
                if values.len() != usize::from(width) {
                    return Err(RunnerError::internal(
                        span,
                        format!(
                            "vector construct expected {width} lanes, got {}",
                            values.len()
                        ),
                    ));
                }
                let values = self.apply_element_display_width(values, aggregate.ty.semantic_id());
                Ok(Value::Vector(Rc::new(RefCell::new(values))))
            }
            MirAggregateKind::Matrix => {
                let Type::Matrix(_, shape) = self.types.get(aggregate.ty.semantic_id()) else {
                    return Err(RunnerError::internal(
                        span,
                        "matrix construct type mismatch",
                    ));
                };
                let Some((rows, columns)) =
                    radix_mir::matrix_shape::literal_matrix_shape(*shape, self.types)
                else {
                    return Err(RunnerError::unsupported(
                        span,
                        "matrix construct non-literal shape",
                    ));
                };
                let values = self.eval_ordered_fields(&aggregate.fields, span)?;
                let expected = usize::from(rows) * usize::from(columns);
                if values.len() != expected {
                    return Err(RunnerError::internal(
                        span,
                        format!(
                            "matrix construct expected {expected} cells, got {}",
                            values.len()
                        ),
                    ));
                }
                let values = self.apply_element_display_width(values, aggregate.ty.semantic_id());
                Ok(Value::Matrix(Rc::new(RefCell::new(
                    super::value::MatrixValue {
                        rows,
                        columns,
                        data: values,
                    },
                ))))
            }
            MirAggregateKind::SharedCell => {
                let mut items = self.eval_ordered_fields(&aggregate.fields, span)?;
                let (Some(content), true) = (items.pop(), items.is_empty()) else {
                    return Err(RunnerError::internal(
                        span,
                        "shared cell construct requires exactly one item",
                    ));
                };
                Ok(Value::SharedCell(Rc::new(RefCell::new(content))))
            }
            MirAggregateKind::ClosureEnvironment(environment_id) => {
                let map = self.eval_named_fields(
                    &aggregate.fields,
                    span,
                    "closure environment construct requires named fields",
                )?;
                Ok(Value::ClosureEnvironment(
                    environment_id,
                    Rc::new(RefCell::new(map)),
                ))
            }
            MirAggregateKind::Struct(def_id) => {
                let map = self.eval_named_fields(
                    &aggregate.fields,
                    span,
                    "struct construct requires named fields",
                )?;
                Ok(Value::Struct(def_id, Rc::new(RefCell::new(map))))
            }
            MirAggregateKind::EnumVariant(def_id) => {
                let items = self.eval_variant_fields(&aggregate.fields, span)?;
                Ok(Value::EnumVariant(def_id, Rc::new(RefCell::new(items))))
            }
        }
    }

    // OPTION, CONVERSION, AND ASSERT

    /// Use `Nil` for absence and unwrapped payloads for presence. Coalescing/chains short-circuit.
    ///
    /// # Errors
    ///
    /// Propagates operand/projection/call errors. Assumed nil unwrap and uncaught alternate returns
    /// are internal errors.
    ///
    /// # Panics
    ///
    /// Asserted nil unwrap calls `Host::abort`, which may panic or exit.
    pub(crate) fn eval_option_value(
        &mut self,
        op: &MirOptionOp,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match op {
            MirOptionOp::None => Ok(Value::Nil),
            MirOptionOp::Some(operand) => self.eval_operand(operand, span),
            MirOptionOp::IsNil(operand) => {
                let value = self.eval_operand(operand, span)?;
                Ok(Value::Bool(matches!(value, Value::Nil)))
            }
            MirOptionOp::IsNotNil(operand) => {
                let value = self.eval_operand(operand, span)?;
                Ok(Value::Bool(!matches!(value, Value::Nil)))
            }
            MirOptionOp::Unwrap { value, mode } => {
                let value = self.eval_operand(value, span)?;
                match value {
                    Value::Nil => match mode {
                        MirOptionUnwrapMode::Assert => self.host.abort("unwrap of nihil"),
                        MirOptionUnwrapMode::Assume => {
                            Err(RunnerError::internal(span, "unwrap assume on nihil"))
                        }
                    },
                    other => Ok(other),
                }
            }
            MirOptionOp::Coalesce { value, fallback } => {
                let value = self.eval_operand(value, span)?;
                if matches!(value, Value::Nil) {
                    self.eval_operand(fallback, span)
                } else {
                    Ok(value)
                }
            }
            MirOptionOp::Chain { base, link } => self.eval_option_chain(base, link, span),
        }
    }

    /// Evaluate in order; array spreads copy current cells.
    fn eval_ordered_fields(
        &mut self,
        fields: &MirAggregateFields,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let MirAggregateFields::Ordered(items) = fields else {
            return Err(RunnerError::internal(
                span,
                "expected ordered aggregate fields",
            ));
        };
        let mut out = Vec::new();
        for item in items {
            match item {
                MirAggregateItem::Operand(operand) => out.push(self.eval_operand(operand, span)?),
                MirAggregateItem::Spread(operand) => {
                    let spread = self.eval_operand(operand, span)?;
                    match spread {
                        Value::Array(cell) => out.extend(cell.borrow().clone()),
                        _ => {
                            return Err(RunnerError::internal(span, "spread operand is not array"));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Evaluate named fields in vector order; duplicates overwrite.
    fn eval_named_fields(
        &mut self,
        fields: &MirAggregateFields,
        span: Span,
        mismatch: &'static str,
    ) -> Result<FxHashMap<Symbol, Value>, RunnerError> {
        let MirAggregateFields::Named(fields) = fields else {
            return Err(RunnerError::internal(span, mismatch));
        };
        let mut map = FxHashMap::default();
        for field in fields {
            map.insert(field.name, self.eval_operand(&field.value, span)?);
        }
        Ok(map)
    }

    /// Key positional payloads by numeric symbols. Named fields turn only the variant-projection
    /// mismatch issue into `Nil`; other failures propagate. Keyed payloads are rejected.
    fn eval_variant_fields(
        &mut self,
        fields: &MirAggregateFields,
        span: Span,
    ) -> Result<FxHashMap<Symbol, Value>, RunnerError> {
        match fields {
            MirAggregateFields::Ordered(_) => {
                let mut out = FxHashMap::default();
                for (idx, value) in self
                    .eval_ordered_fields(fields, span)?
                    .into_iter()
                    .enumerate()
                {
                    out.insert(Symbol(idx as u32), value);
                }
                Ok(out)
            }
            MirAggregateFields::Named(items) => {
                let mut out = FxHashMap::default();
                for item in items {
                    let value = match self.eval_operand(&item.value, span) {
                        Ok(value) => value,
                        Err(err) if err.issue == "runner_variant_field_projection_mismatch" => {
                            Value::Nil
                        }
                        Err(err) => return Err(err),
                    };
                    out.insert(item.name, value);
                }
                Ok(out)
            }
            MirAggregateFields::Keyed(_) => Err(RunnerError::internal(
                span,
                "variant construct requires payload fields",
            )),
        }
    }

    /// Validate an optional runtime shape before reading the source. Nil recovery precedes implicit
    /// stores and cast/proven/runtime dispatch; `conversio.rs` owns runtime conversion. Even an
    /// unused shape operand must validate, so recovery cannot suppress its failure.
    ///
    /// # Errors
    ///
    /// Rejects arity/carrier/shape mismatches and propagates store/conversion/recovery failures.
    /// `RUNNER_RECOVERY_FRAME_RETURNED` signals that recovery left the frame.
    pub(crate) fn eval_convert(
        &mut self,
        conversion: &MirConversion,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let (source, shape) = match args {
            [source] => (source, None),
            // A second operand supplies runtime tensor extents.
            [source, shape] => (source, Some(self.conversion_shape_arg(shape, span)?)),
            _ => return Err(RunnerError::internal(span, "conversion runtime arity")),
        };
        let value = self.eval_operand(source, span)?;
        if matches!(value, Value::Nil)
            && let Some(recovery) = &conversion.recovery
        {
            return self.eval_recovery(recovery, span);
        }
        if let Some(site) = &conversion.store
            && let Some(stored) =
                self.eval_implicit_store(site, conversion.target_ty.semantic_id(), &value, span)
        {
            return stored;
        }
        match conversion.flavor {
            MirConversionFlavor::Cast => self.eval_cast(value, &conversion.target_ty, span),
            MirConversionFlavor::Runtime => match shape {
                Some(shape) => self.eval_runtime_convert_shaped(conversion, value, shape, span),
                None => self.eval_runtime_convert(conversion, value, span),
            },
            MirConversionFlavor::Proven => {
                self.eval_proven_narrow(value, &conversion.target_ty, span)
            }
        }
    }

    /// Choose a proven integer's carrier. Rejects unsupported pairs/shared-range overflow, but does
    /// not recheck narrower target widths.
    fn eval_proven_narrow(
        &self,
        value: Value,
        target_ty: &radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let target = self.types.get(target_ty.semantic_id());
        match (value, target) {
            (Value::Int(v), Type::Primitive(Primitive::Numerus)) => Ok(Value::Int(v)),
            (Value::Int(v), Type::SizedNumeric(Primitive::Numerus, width)) => {
                crate::exact_int::exact_carrier(i128::from(v), *width).ok_or_else(|| {
                    RunnerError::internal(span, "proven narrowing does not fit its target")
                })
            }
            (other, target) => Err(RunnerError::internal(
                span,
                format!("unsupported proven narrowing from {other:?} to {target:?}"),
            )),
        }
    }

    /// Cast Int to Float or Bool to Int; unsupported pairs fail.
    fn eval_cast(
        &self,
        value: Value,
        target_ty: &radix_mir::MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let target = self.types.get(target_ty.semantic_id());
        match (value, target) {
            (
                Value::Int(v),
                Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _),
            ) => Ok(Value::Float(v as f64)),
            (
                Value::Bool(v),
                Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _),
            ) => Ok(Value::Int(i64::from(v))),
            (other, target) => Err(RunnerError::internal(
                span,
                format!("unsupported cast from {other:?} to {target:?}"),
            )),
        }
    }

    /// Compute host `powf` from Int/UInt/Float operands; reject other carriers.
    fn eval_float_pow(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [base, exponent] = args else {
            return Err(RunnerError::internal(span, "pow arity"));
        };
        let base = self.eval_operand(base, span)?;
        let exponent = self.eval_operand(exponent, span)?;
        let as_float = |value: Value| match value {
            Value::Float(v) => Ok(v),
            Value::Int(v) => Ok(v as f64),
            Value::UInt(v) => Ok(v as f64),
            other => Err(RunnerError::internal(
                span,
                format!("pow requires float operands, got {other:?}"),
            )),
        };
        Ok(Value::Float(as_float(base)?.powf(as_float(exponent)?)))
    }

    /// Match enum parents through metadata or compare struct/variant IDs; no primitive tags are
    /// tested.
    fn nominal_type_check_matches(&self, value: &Value, target: &Type) -> bool {
        match (value, target) {
            (Value::EnumVariant(def, _), Type::Enum(target)) => self
                .context
                .variant_parents
                .get(def)
                .is_some_and(|parent| parent == target),
            // Variant member types use Struct with the variant definition ID, distinct from real
            // structs.
            (Value::Struct(def, _) | Value::EnumVariant(def, _), Type::Struct(target)) => {
                def == target
            }
            _ => false,
        }
    }

    /// Test carrier families and nominal identities, recursively accepting any matching union
    /// member. Collection element parameters, capacities, and float widths are not inspected.
    fn type_check_matches(&self, value: &Value, target: &Type) -> bool {
        if let Type::Union(members) = target {
            return members
                .iter()
                .any(|member| self.type_check_matches(value, self.types.get(*member)));
        }
        let nominal_match = self.nominal_type_check_matches(value, target);
        nominal_match
            || integer_tag_matches(value, target)
            || matches!(
                (value, target),
                (Value::Nil, Type::Primitive(Primitive::Nihil))
                    | (Value::Bool(_), Type::Primitive(Primitive::Bivalens))
                    | (
                        Value::Float(_),
                        Type::Primitive(Primitive::Fractus)
                            | Type::SizedNumeric(Primitive::Fractus, _)
                    )
                    | (
                        Value::Str(_),
                        Type::Primitive(Primitive::Textus | Primitive::Ascii)
                    )
                    | (
                        Value::Ascii(_),
                        Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
                    )
                    | (
                        Value::Octeti(_),
                        Type::Primitive(Primitive::Octeti)
                            | Type::Array(_)
                            | Type::BoundedOcteti { .. }
                    )
                    | (
                        Value::Array(_),
                        Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
                    )
                    | (Value::Map(_), Type::Map(_, _))
                    | (Value::Ledger(_), Type::Ledger(_, _))
                    | (Value::Set(_), Type::Set(_))
                    | (
                        Value::Instans(_),
                        Type::Primitive(Primitive::Instans) | Type::SizedInstans(_)
                    )
                    | (Value::Regex(_), Type::Primitive(Primitive::Regex))
                    | (Value::Match(_), Type::Primitive(Primitive::Match))
                    | (Value::Unit, Type::Primitive(Primitive::Vacuum))
                    | (_, Type::Primitive(Primitive::Valor | Primitive::Ignotum))
            )
    }

    /// Apply a positive/negated carrier tag test using the semantic target.
    fn eval_type_check(
        &mut self,
        op: &MirTypeCheckOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [operand] = args else {
            return Err(RunnerError::internal(span, "type_check runtime arity"));
        };
        let value = self.eval_operand(operand, span)?;
        let target = self.types.get(op.ty.semantic_id());
        let matches = self.type_check_matches(&value, target);
        Ok(Value::Bool(if op.positive { matches } else { !matches }))
    }

    /// Evaluate arguments once, check size witnesses, then extent equality relations. Witness
    /// failures use `size_lift_negative`; relations retain shape-specific issues.
    fn eval_tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let arguments = args
            .iter()
            .map(|argument| self.eval_operand(argument, span))
            .collect::<Result<Vec<_>, _>>()?;
        for binding in &check.size_bindings {
            // A bad size witness fails the size lift, not a shape equality relation.
            recoverable_shape_expression_value(&binding.witness, &arguments, span).map_err(
                |error| RunnerError::internal_with_issue(span, error.message, "size_lift_negative"),
            )?;
        }
        for relation in &check.relations {
            let left = recoverable_shape_expression_value(&relation.left, &arguments, span)?;
            let right = recoverable_shape_expression_value(&relation.right, &arguments, span)?;
            if left != right {
                return Err(RunnerError::internal_with_issue(
                    span,
                    format!("tensor runtime shape mismatch: {left} != {right}"),
                    "runner_tensor_shape_mismatch",
                ));
            }
        }
        Ok(Value::Unit)
    }

    /// Return a checked u64 extent as Float, possibly losing precision.
    fn eval_tensor_shape_size(
        &mut self,
        expression: &MirShapeExpr,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let arguments = args
            .iter()
            .map(|argument| self.eval_operand(argument, span))
            .collect::<Result<Vec<_>, _>>()?;
        let extent = recoverable_shape_expression_value(expression, &arguments, span)?;
        Ok(Value::Float(extent as f64))
    }

    /// Abort on false, rendering the optional message only then; true returns `Unit`.
    fn eval_assert(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let Some(cond) = args.first() else {
            return Err(RunnerError::internal(span, "assert runtime arity"));
        };
        if !self.eval_operand(cond, span)?.as_bool(span)? {
            let message = if let Some(arg) = args.get(1) {
                let value = self.eval_operand(arg, span)?;
                self.prepare_tensor_escape(value, span)?.display(
                    self.interner,
                    self.field_order(),
                    span,
                )?
            } else {
                "assertion failed".to_owned()
            };
            self.host.abort(&message);
        }
        Ok(Value::Unit)
    }

    /// Render and abort, prefixing registered enum faults with their stable code.
    fn eval_panic(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [arg] = args else {
            return Err(RunnerError::internal(span, "panic runtime arity"));
        };
        let message = self.eval_operand(arg, span)?;
        // Prefix registered faults with their stable code without rewriting the variant display.
        let fault_code = match &message {
            Value::EnumVariant(def, _) => self
                .context
                .display_names
                .get(def)
                .and_then(|name| fault_code_for_display_name(name)),
            _ => None,
        };
        let message = self.prepare_tensor_escape(message, span)?;
        let message = message.display(self.interner, self.field_order(), span)?;
        let message = match fault_code {
            Some(code) => format!("{code} {message}"),
            None => message,
        };
        self.host.abort(&message);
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
            MirCollectionOp::Length => {
                let [receiver] = args else {
                    return Err(RunnerError::internal(span, "collection length arity"));
                };
                let value = self.eval_operand(receiver, span)?;
                let len = match value {
                    Value::Array(cell) => cell.borrow().len(),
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
                    Value::Octeti(bytes) => bytes.len(),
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
                if let (Value::Array(cell), Type::Array(_)) =
                    (&receiver, self.types.get(return_ty.semantic_id()))
                    && let Some((start, end)) = window_bounds(&index, span)?
                {
                    let items = cell.borrow();
                    let Some((start, end)) = window_inside(start, end, items.len()) else {
                        return Err(window_failure(
                            RunnerError::internal_with_issue(
                                span,
                                list_window_outside(start, end, items.len()),
                                "runner_list_window_out_of_bounds",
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
                // Dynamic cells admit Nil even without an explicit Option type; strict cells reject
                // misses.
                let item = if matches!(
                    self.types.get(return_ty.semantic_id()),
                    Type::Option(_) | Type::Primitive(Primitive::Valor | Primitive::Ignotum)
                ) {
                    Self::optional_collection_index(receiver, &index, span)?
                } else {
                    Self::collection_index(receiver, &index, span)?
                };
                Ok(self.widen_declared_textus(return_ty.semantic_id(), item))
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
                let item = self.eval_operand(item, span)?;
                match receiver {
                    Value::Array(cell) => {
                        if let Some(capacity) = self.collection_capacity(receiver_operand, span)?
                            && cell.borrow().len() >= capacity
                        {
                            return Err(RunnerError::internal_with_issue(
                                span,
                                "bounded collection push at capacity",
                                "runner_collection_push_capacity",
                            ));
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
                    Value::Octeti(mut bytes) => {
                        if let Some(capacity) = self.collection_capacity(receiver_operand, span)?
                            && bytes.len() >= capacity
                        {
                            return Err(RunnerError::internal_with_issue(
                                span,
                                "bounded collection push at capacity",
                                "runner_collection_push_capacity",
                            ));
                        }
                        bytes.push(byte_from_value(&item, span)?);
                        // Octeti owns its bytes, so place receivers need write-back for mutation to
                        // persist.
                        if let MirOperand::Place(place) = receiver_operand {
                            self.write_place(place, Value::Octeti(bytes), span)?;
                            Ok(Value::Unit)
                        } else {
                            Ok(Value::Octeti(bytes))
                        }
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
                let item = self.eval_operand(item, span)?;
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
                let (Value::Array(items), Value::Array(keys)) = (
                    self.eval_operand(receiver, span)?,
                    self.eval_operand(keys, span)?,
                ) else {
                    return Err(RunnerError::internal(
                        span,
                        "sort_by_keys operand type mismatch",
                    ));
                };
                let items = items.borrow();
                let keys = keys.borrow();
                if items.len() != keys.len() {
                    return Err(RunnerError::internal(span, "sort_by_keys length mismatch"));
                }
                // Stable sorting preserves source order among equal keys.
                let mut order: Vec<usize> = (0..items.len()).collect();
                order.sort_by(|&a, &b| super::value::compare_sort_values(&keys[a], &keys[b]));
                let sorted = order
                    .into_iter()
                    .map(|index| items[index].clone())
                    .collect();
                Ok(Value::Array(Rc::new(RefCell::new(sorted))))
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
            MirCollectionOp::Absolute => self.map_numeric(
                args,
                span,
                return_ty,
                f64::abs,
                i128::abs,
                Some(handroll::Magnus::abs),
            ),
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
            MirCollectionOp::TensorFlatten => self.tensor_flatten(args, span),
            MirCollectionOp::TensorMaterialize => self.tensor_materialize(args, span),
            MirCollectionOp::TensorSlice => self.tensor_slice(args, span),
            MirCollectionOp::TensorSliceNd => self.tensor_slice_nd(args, span),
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
            MirCollectionOp::TensorCausalMaskedSoftmax => {
                self.tensor_causal_masked_softmax(args, span)
            }
            // These operations have no interpreter bodies; refuse rather than invent an expansion.
            MirCollectionOp::TensorQuantizedMatMul => {
                Err(RunnerError::unsupported(span, "quantized matmul"))
            }
            MirCollectionOp::TensorGroupedMatMul => {
                Err(RunnerError::unsupported(span, "grouped matmul"))
            }
            MirCollectionOp::TensorBatchedAttention => {
                Err(RunnerError::unsupported(span, "batched attention"))
            }
            MirCollectionOp::TensorSsmConv1d => Err(RunnerError::unsupported(span, "ssm conv1d")),
            MirCollectionOp::TensorSsmScan => Err(RunnerError::unsupported(span, "ssm scan")),
            MirCollectionOp::TensorDiv => {
                self.tensor_elementwise_or_scalar(args, span, "tensor div", numeric_div, return_ty)
            }
            MirCollectionOp::TensorNeg => self.tensor_neg(args, span),
            MirCollectionOp::TensorMath(function) => {
                self.tensor_math(function, args, span, return_ty)
            }
            MirCollectionOp::ScalarMath(function) => {
                self.scalar_math(function, args, span, return_ty)
            }
            MirCollectionOp::TensorGelu => self.tensor_gelu(args, span),
            MirCollectionOp::TensorRelu => self.tensor_relu(args, span),
            MirCollectionOp::TensorSoftmax => self.tensor_softmax(args, span),
            MirCollectionOp::TensorCruxEntropia => self.tensor_crux_entropia(args, span),
            MirCollectionOp::TensorTranspose => self.tensor_transpose(args, span),
            MirCollectionOp::SparseGet => self.sparse_get(args, span),
            MirCollectionOp::SparseSet => self.sparse_set(args, span),
            MirCollectionOp::Round => self.map_numeric(
                args,
                span,
                return_ty,
                f64::round_ties_even,
                std::convert::identity,
                None,
            ),
            MirCollectionOp::Floor => self.map_numeric(
                args,
                span,
                return_ty,
                f64::floor,
                std::convert::identity,
                None,
            ),
            MirCollectionOp::Ceiling => self.map_numeric(
                args,
                span,
                return_ty,
                f64::ceil,
                std::convert::identity,
                None,
            ),
            MirCollectionOp::Truncate => self.map_numeric(
                args,
                span,
                return_ty,
                f64::trunc,
                std::convert::identity,
                None,
            ),
            MirCollectionOp::Keys => self.eval_map_snapshot(args, span, false),
            MirCollectionOp::Values => self.eval_map_snapshot(args, span, true),
            MirCollectionOp::Put => {
                let [receiver, key, value] = args else {
                    return Err(RunnerError::internal(span, "collection put arity"));
                };
                let receiver = self.eval_operand(receiver, span)?;
                let key = self.eval_operand(key, span)?;
                let value = self.eval_operand(value, span)?;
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
                    Value::Str(text) => Ok(Value::Str(
                        crate::text_slice::slice_text_by_characters(&text, start, end).into(),
                    )),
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
            | MirCollectionOp::IsSuperset => self.eval_set_algebra(op, args, span),
        }
    }

    // TENSOR, SPARSE, AND INTERVAL OPS

    /// Return a fresh dimension list from a tensor, or `[rows, columns]` from a register matrix.
    fn tensor_shape(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor shape arity"));
        };
        match self.eval_operand(receiver, span)? {
            Value::Tensor(cell) => {
                let shape = cell
                    .borrow()
                    .shape
                    .iter()
                    .copied()
                    .map(Value::Int)
                    .collect();
                Ok(array_value(shape))
            }
            Value::Matrix(matrix) => {
                let borrow = matrix.borrow();
                let shape = vec![
                    Value::Int(i64::from(borrow.rows)),
                    Value::Int(i64::from(borrow.columns)),
                ];
                Ok(array_value(shape))
            }
            other => Err(RunnerError::internal(
                span,
                format!("tensor receiver type mismatch: {other:?}"),
            )),
        }
    }

    /// Create a storage-sharing reshape; element count must match and the layout must admit the
    /// view.
    fn tensor_reshape(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, shape] = args else {
            return Err(RunnerError::internal(span, "tensor reshape arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = self.shape_arg(shape, span, ERR_FORMA_RESHAPE_COUNT)?;
        let borrow = tensor.borrow();
        let count = borrow
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor reshape input layout is invalid"))?;
        Self::ensure_tensor_element_count(&shape, count, span, ERR_FORMA_ELEMENT_COUNT)?;
        let view = borrow.reshaped_view(shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor reshape requires a layout-preserving view")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Read tensor or matrix coordinates. Non-option results reject misses; option results return
    /// `Nil`. Invalid coordinate carriers still fail, and device-read or custom-edge errors are not
    /// misses.
    fn tensor_get(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, index] = args else {
            return Err(RunnerError::internal(span, "tensor get arity"));
        };
        let tensor = match self.eval_operand(receiver, span)? {
            Value::Tensor(cell) => cell,
            // Matrices share coordinate rules but have a separate register-value backing.
            Value::Matrix(matrix) => {
                return self.matrix_tensor_get(&matrix, index, return_ty, span);
            }
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor receiver type mismatch: {other:?}"),
                ));
            }
        };
        // Retain validated index cells to avoid an extent-vector allocation.
        let index = self.index_cells_arg(index, span, ERR_ACCIPE_INVALID_INDEX)?;
        let checked = !matches!(self.types.get(return_ty.semantic_id()), Type::Option(_));
        self.tensor_get_at_cells(&tensor, &index.borrow(), checked, span)
    }

    /// Read two matrix coordinates; optional misses yield `Nil`, strict misses fail.
    fn matrix_tensor_get(
        &mut self,
        matrix: &Rc<RefCell<MatrixValue>>,
        index: &MirOperand,
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let index = self.index_cells_arg(index, span, ERR_ACCIPE_INVALID_INDEX)?;
        let checked = !matches!(self.types.get(return_ty.semantic_id()), Type::Option(_));
        let cell = matrix_coordinates(&index.borrow()).and_then(|(row, column)| {
            let borrow = matrix.borrow();
            if row < borrow.rows && column < borrow.columns {
                borrow.cell(row, column).cloned()
            } else {
                None
            }
        });
        match cell {
            Some(value) => Ok(value),
            None if checked => Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX)),
            None => Ok(Value::Nil),
        }
    }

    /// Apply a checked coordinate store through tensor or matrix shared storage, returning `Unit`.
    fn tensor_set(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, index, value] = args else {
            return Err(RunnerError::internal(span, "tensor set arity"));
        };
        self.write_tensor_element(receiver, index, value, span)
    }

    /// Read the dense backing used for sparse tensors; invalid coordinates or absent cells are
    /// errors.
    fn sparse_get(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, index] = args else {
            return Err(RunnerError::internal(span, "sparse get arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let index = self.shape_arg(index, span, ERR_ACCIPE_INVALID_INDEX)?;
        let shape = tensor.borrow().shape.clone();
        let Some(offset) = tensor_flat_offset(&shape, &index) else {
            return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
        };
        self.tensor_read_at(&tensor, offset, span)?
            .ok_or_else(|| RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX))
    }

    /// Return intersected interval bounds or `Nil` for empty; steps are discarded.
    fn interval_intersect(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "interval intersect arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        interval_intersection(&left, &right, span).map(|value| value.unwrap_or(Value::Nil))
    }

    /// Return merged interval bounds or `Nil` for a gap; steps are discarded.
    fn interval_union(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "interval union arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        interval_union_value(&left, &right, span).map(|value| value.unwrap_or(Value::Nil))
    }

    /// Count signed-integer members with positive step, saturating at `i64::MAX`.
    fn interval_length(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [interval] = args else {
            return Err(RunnerError::internal(span, "interval length arity"));
        };
        let interval = self.eval_operand(interval, span)?;
        let (start, end, inclusive, step) = interval_parts(&interval, span)?;
        // This path accepts only signed carriers, not UInt or arbitrary-precision bounds.
        let (Value::Int(start), Value::Int(end)) = (start, end) else {
            return Err(RunnerError::internal(
                span,
                "interval length requires numerus bounds",
            ));
        };
        let step = interval_step(step.as_ref(), span)?;
        Ok(Value::Int(interval_member_count(
            start, end, inclusive, step,
        )))
    }

    /// Test directed bounds then stride; unordered comparisons do not match.
    fn interval_contains(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [interval, value] = args else {
            return Err(RunnerError::internal(span, "interval contains arity"));
        };
        let interval = self.eval_operand(interval, span)?;
        let value = self.eval_operand(value, span)?;
        let (start, end, inclusive, step) = interval_parts(&interval, span)?;
        let step = interval_step(step.as_ref(), span)?;
        let ascending =
            interval_numeric_ordering(&start, &end, span)?.is_some_and(std::cmp::Ordering::is_le);
        let item_from_start = interval_numeric_ordering(&value, &start, span)?;
        let item_from_end = interval_numeric_ordering(&value, &end, span)?;
        let on_window = if ascending {
            item_from_start.is_some_and(std::cmp::Ordering::is_ge)
                && if inclusive {
                    item_from_end.is_some_and(std::cmp::Ordering::is_le)
                } else {
                    item_from_end.is_some_and(std::cmp::Ordering::is_lt)
                }
        } else {
            item_from_start.is_some_and(std::cmp::Ordering::is_le)
                && if inclusive {
                    item_from_end.is_some_and(std::cmp::Ordering::is_ge)
                } else {
                    item_from_end.is_some_and(std::cmp::Ordering::is_gt)
                }
        };
        if !on_window {
            return Ok(Value::Bool(false));
        }
        Ok(Value::Bool(interval_on_step(
            &start, &value, step, ascending, span,
        )?))
    }

    /// Intersect intervals, or clamp Int/inclusive Float inputs; ignore steps. Empty integer
    /// windows return the input; empty intersections fail. Float NaN/reversed bounds can panic.
    fn interval_clamp(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [source, target] = args else {
            return Err(RunnerError::internal(span, "interval clamp arity"));
        };
        let source = self.eval_operand(source, span)?;
        let target = self.eval_operand(target, span)?;
        if matches!(source, Value::Tuple(_)) {
            return interval_intersection(&source, &target, span)?.ok_or_else(|| {
                RunnerError::internal(span, "interval clamp produced an empty interval")
            });
        }
        let (start, end, inclusive, _step) = interval_parts(&target, span)?;
        match (source, start, end) {
            (Value::Int(value), Value::Int(start), Value::Int(end)) => {
                let upper = if inclusive {
                    end
                } else {
                    end.saturating_sub(1)
                };
                if upper < start {
                    // An empty window has no clamp target; return the input rather than panic on
                    // min > max.
                    Ok(Value::Int(value))
                } else {
                    Ok(Value::Int(value.clamp(start, upper)))
                }
            }
            (Value::Float(value), Value::Float(start), Value::Float(end)) if inclusive => {
                Ok(Value::Float(value.clamp(start, end)))
            }
            _ => Err(RunnerError::internal(
                span,
                "unsupported interval clamp bound type",
            )),
        }
    }

    /// Materialize signed bounds into an array or typed rank-one tensor; other result types fail.
    fn interval_materialize(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [interval] = args else {
            return Err(RunnerError::internal(span, "interval materialize arity"));
        };
        let interval = self.eval_operand(interval, span)?;
        let (Value::Int(start), Value::Int(end), inclusive, step) =
            interval_parts(&interval, span)?
        else {
            return Err(RunnerError::internal(
                span,
                "interval materialize requires numerus bounds",
            ));
        };
        let step = interval_step(step.as_ref(), span)?;
        let values = interval_members(start, end, inclusive, step, span)?;
        match self.types.get(return_ty.semantic_id()) {
            Type::Array(_) => Ok(array_value(values)),
            Type::Tensor(element, _) => {
                let element = *element;
                let len = i64::try_from(values.len()).map_err(|_| {
                    RunnerError::internal(span, "interval materialization length overflow")
                })?;
                tensor_value_typed(self.types, values, Some(element), vec![len], span)
            }
            _ => Err(RunnerError::internal(
                span,
                "interval materialize result type mismatch",
            )),
        }
    }

    /// Get a direct modular/saturating word width; other types yield `None`.
    fn word_family_width_of(&self, ty: MirType) -> Option<NumericWidth> {
        match self.types.get(ty.semantic_id()) {
            Type::ModularWord(width) | Type::SaturatingWord(width) => Some(*width),
            _ => None,
        }
    }

    /// Write the dense sparse carrier through the tensor store path.
    fn sparse_set(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, index, value] = args else {
            return Err(RunnerError::internal(span, "sparse set arity"));
        };
        self.write_tensor_element(receiver, index, value, span)
    }

    /// Store through shared tensor/matrix coordinates and view strides; reject edge views or
    /// invalid indices.
    fn write_tensor_element(
        &mut self,
        receiver: &MirOperand,
        index: &MirOperand,
        value: &MirOperand,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let tensor = match self.eval_operand(receiver, span)? {
            Value::Tensor(cell) => cell,
            // Matrix stores mutate the shared register backing, preserving alias visibility.
            Value::Matrix(matrix) => {
                return self.write_matrix_element(&matrix, index, value, span);
            }
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor receiver type mismatch: {other:?}"),
                ));
            }
        };
        let index = self.shape_arg(index, span, ERR_PONDE_INVALID_INDEX)?;
        let value = self.eval_operand(value, span)?;
        let borrow = tensor.borrow();
        let Some(offset) = tensor_flat_offset(&borrow.shape, &index) else {
            return Err(RunnerError::internal(span, ERR_PONDE_INVALID_INDEX));
        };
        // Physical bounds alone are insufficient for strided/expanded views; use the logical
        // writer.
        borrow
            .set_value_at(offset, value)
            .ok_or_else(|| RunnerError::internal(span, ERR_PONDE_INVALID_INDEX))?;
        Ok(Value::Unit)
    }

    /// Mutate a shared matrix cell; invalid coordinates/backing fail.
    fn write_matrix_element(
        &mut self,
        matrix: &Rc<RefCell<MatrixValue>>,
        index: &MirOperand,
        value: &MirOperand,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let index = self.index_cells_arg(index, span, ERR_PONDE_INVALID_INDEX)?;
        let value = self.eval_operand(value, span)?;
        let written = matrix_coordinates(&index.borrow()).is_some_and(|(row, column)| {
            let mut borrow = matrix.borrow_mut();
            row < borrow.rows
                && column < borrow.columns
                && borrow
                    .cell_mut(row, column)
                    .map(|cell| *cell = value)
                    .is_some()
        });
        if !written {
            return Err(RunnerError::internal(span, ERR_PONDE_INVALID_INDEX));
        }
        Ok(Value::Unit)
    }

    /// Return a fresh filled tensor; preserve shape/compatible backing kind.
    fn tensor_fill(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, value] = args else {
            return Err(RunnerError::internal(span, "tensor fill arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let value = self.eval_operand(value, span)?;
        let values = self.tensor_fill_values(&tensor, value, span)?;
        let shape = tensor.borrow().shape.clone();
        tensor_value_kind(values, tensor_kind(&tensor), shape, span)
    }

    /// Fill existing storage for dropped-result statements, returning `Unit`. Aliases see writes
    /// through view strides; bound-result fills instead use `tensor_fill`.
    ///
    /// # Errors
    ///
    /// Propagates operand/broadcast/layout failures and refuses edge-view writes. No rollback.
    pub(crate) fn tensor_fill_in_place(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, value] = args else {
            return Err(RunnerError::internal(span, "tensor fill arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let value = self.eval_operand(value, span)?;
        let values = self.tensor_fill_values(&tensor, value, span)?;
        // The cloned layout still shares its allocation, so writes remain visible through aliases.
        let snapshot = tensor.borrow().clone();
        for (index, value) in values.into_iter().enumerate() {
            snapshot.set_value_at(index, value).ok_or_else(|| {
                RunnerError::internal(span, "tensor fill receiver is a lazy edge view")
            })?;
        }
        Ok(Value::Unit)
    }

    /// Repeat scalar fills. Tensor fill count must be nonzero and divide the target count. Prefix
    /// shapes repeat each cell; other shapes cycle the block, without requiring a matching suffix.
    fn tensor_fill_values(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        value: Value,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let borrow = tensor.borrow();
        let shape = borrow.shape.clone();
        let count = borrow
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor fill input layout is invalid"))?;
        match value {
            Value::Tensor(fill_cell) => {
                let fill_shape = fill_cell.borrow().shape.clone();
                let fill_data = self.tensor_logical_values(&fill_cell, span)?;
                let fill_count = fill_data.len();
                if fill_count == 0 || count % fill_count != 0 {
                    return Err(RunnerError::internal(
                        span,
                        "tensor fill: fill tensor element count must divide receiver element count",
                    ));
                }
                let repeats = count / fill_count;
                if shape.starts_with(&fill_shape) {
                    // Prefix fills repeat cells across trailing dimensions.
                    Ok(fill_data
                        .iter()
                        .flat_map(|v| std::iter::repeat_n(v, repeats))
                        .cloned()
                        .collect())
                } else {
                    // Other shapes tile the whole block, without a suffix-shape check.
                    Ok(fill_data.iter().cycle().take(count).cloned().collect())
                }
            }
            _ => Ok(vec![value; count]),
        }
    }

    /// Allocate from `[_receiver, fill, shape]` using the result element type; receiver is unread.
    fn tensor_create(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [_receiver, fill, shape] = args else {
            return Err(RunnerError::internal(span, "tensor create arity"));
        };
        let shape = self.shape_arg(shape, span, ERR_CREA_INVALID_SHAPE)?;
        let fill = self.eval_operand(fill, span)?;
        let count = tensor_element_count(&shape, span)?;
        let element = self.tensor_element_type(return_ty);
        tensor_value_typed(self.types, vec![fill; count], element, shape, span)
    }

    /// Construct from a list with exact count, or pad with an explicit fill operand. Literal result
    /// dimensions override the lowered shape operand; oversized padded input is an internal error.
    fn tensor_from_flat(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        // Generic lowering may retain unresolved shape operands; prefer instantiated literal
        // dimensions.
        let static_shape = radix_mir::lista_tensor_conversio::literal_tensor_dims(
            return_ty.semantic_id(),
            self.types,
        );
        let [_receiver, flat, shape, fill] = args else {
            // The padded form carries a real fill operand for cells beyond the list length.
            let [_receiver, flat, shape] = args else {
                return Err(RunnerError::internal(span, "tensor from flat arity"));
            };
            return self.tensor_from_flat_exact(flat, shape, static_shape, return_ty, span);
        };
        let flat = self.array_arg(flat, span)?;
        let shape = self.conversion_shape_arg(shape, span)?;
        let shape = static_shape.unwrap_or(shape);
        let count = tensor_shape_element_count(&shape)
            .ok_or_else(|| RunnerError::internal(span, ERR_ELEMENT_COUNT_OVERFLOW))?;
        // Never read unused capacity slots; pad only with the explicit caller value.
        if flat.len() > count {
            return Err(RunnerError::internal(
                span,
                radix_mir::lista_tensor_conversio::LISTA_TO_TENSOR_STRUCTA_COUNT_MSG,
            ));
        }
        let fill = self.eval_operand(fill, span)?;
        let mut data = flat;
        data.resize(count, fill);
        let element = self.tensor_element_type(return_ty);
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Require exact list length against static shape, or runtime shape if static dimensions are
    /// absent.
    fn tensor_from_flat_exact(
        &mut self,
        flat: &MirOperand,
        shape: &MirOperand,
        static_shape: Option<Vec<i64>>,
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let flat = self.array_arg(flat, span)?;
        let shape = self.conversion_shape_arg(shape, span)?;
        let shape = static_shape.unwrap_or(shape);
        Self::ensure_tensor_element_count(
            &shape,
            flat.len(),
            span,
            radix_mir::lista_tensor_conversio::LISTA_TO_TENSOR_STRUCTA_COUNT_MSG,
        )?;
        let element = self.tensor_element_type(return_ty);
        tensor_value_typed(self.types, flat, element, shape, span)
    }

    /// Copy logical cells into an array; reject unresolved shifts.
    fn tensor_flatten(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor flatten arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        if tensor.borrow().has_unresolved_edge_shift() {
            return Err(RunnerError::internal(
                span,
                "tensor flatten cannot escape unresolved shifted edges",
            ));
        }
        let data = self.tensor_logical_values(&tensor, span)?;
        Ok(array_value(data))
    }

    /// Copy logical cells into a contiguous tensor; reject unresolved shifts.
    fn tensor_materialize(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor materialize arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = tensor.borrow().shape.clone();
        if tensor.borrow().has_unresolved_edge_shift() {
            return Err(RunnerError::internal(
                span,
                "tensor materialize cannot escape unresolved shifted edges",
            ));
        }
        let data = self.tensor_logical_values(&tensor, span)?;
        tensor_value_kind(data, tensor_kind(&tensor), shape, span)
    }

    /// Share an expanded view using list/tensor shape witnesses; reject incompatible shapes.
    fn tensor_expand(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, target_shape] = args else {
            return Err(RunnerError::internal(span, "tensor expand arity"));
        };
        let target_shape = match self.eval_operand(target_shape, span)? {
            // Specialization may supply a tensor whose shape witnesses the target extents.
            Value::Tensor(witness) => witness.borrow().shape.clone(),
            _ => self.shape_arg(target_shape, span, ERR_CREA_INVALID_SHAPE)?,
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let borrow = tensor.borrow();
        let view = borrow.expanded_view(target_shape).ok_or_else(|| {
            RunnerError::internal(span, "tensor expanded shape is incompatible with receiver")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Snapshot logical source cells before destination checks/writes, allowing overlapping
    /// aliases. Require equal shapes and a non-edge destination; retain allocation identity.
    /// Writes are not rolled back.
    fn tensor_copy_into(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [dest, src] = args else {
            return Err(RunnerError::internal(span, "tensor copy into arity"));
        };
        let dest = self.tensor_arg(dest, span)?;
        let src = self.tensor_arg(src, span)?;
        let values = self.tensor_logical_values(&src, span)?;
        let src_shape = src.borrow().shape.clone();
        let dest_snapshot = dest.borrow().clone();
        if dest_snapshot.shape != src_shape {
            return Err(RunnerError::internal(
                span,
                "tensor copy into shape mismatch",
            ));
        }
        if !dest_snapshot.edge_ops.is_empty() {
            return Err(RunnerError::internal(
                span,
                "tensor copy into destination is a lazy view",
            ));
        }
        for (index, value) in values.into_iter().enumerate() {
            dest_snapshot.set_value_at(index, value).ok_or_else(|| {
                RunnerError::internal(span, "tensor copy into destination layout")
            })?;
        }
        Ok(Value::Unit)
    }

    /// Append an unresolved shift to a shared view; signed offsets must match rank.
    fn tensor_shift(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, offsets] = args else {
            return Err(RunnerError::internal(span, "tensor shift arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let offsets = match self.eval_operand(offsets, span)? {
            Value::Array(offsets) | Value::Vector(offsets) => offsets.borrow().clone(),
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor shift offsets are not an array or vector: {other:?}"),
                ));
            }
        };
        let shift = offsets
            .into_iter()
            .map(|offset| match offset {
                Value::Int(offset) => Ok(i128::from(offset)),
                other => Err(RunnerError::internal(
                    span,
                    format!("tensor shift offset is not numerus: {other:?}"),
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut view = tensor.borrow().clone();
        if shift.len() != view.shape.len() {
            return Err(RunnerError::internal(
                span,
                "tensor shift offset rank differs from receiver rank",
            ));
        }
        view.push_edge_shift(super::tensor_edge::TensorEdgeDescriptor::shifted(shift));
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Resolve an unresolved shift with a builtin/custom policy; fail if none exists.
    fn tensor_limes(
        &mut self,
        policy: &MirEdgePolicy,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor edge resolution arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let mut view = tensor.borrow().clone();
        let resolution = match policy {
            MirEdgePolicy::Builtin(policy) => TensorEdgeResolution::Builtin(match policy {
                MirBuiltinEdgePolicy::Clamp => BuiltinEdgePolicy::Clamp,
                MirBuiltinEdgePolicy::Reflect => BuiltinEdgePolicy::Reflect,
                MirBuiltinEdgePolicy::Wrap => BuiltinEdgePolicy::Wrap,
            }),
            MirEdgePolicy::Custom {
                policy_def,
                remap,
                transform,
            } => TensorEdgeResolution::Custom(CustomEdgePolicyId {
                policy_def: *policy_def,
                remap: *remap,
                transform: *transform,
            }),
        };
        if !view.resolve_edge_shift(resolution) {
            return Err(RunnerError::internal(
                span,
                "tensor edge resolution requires an unresolved edge descriptor",
            ));
        }
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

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

    /// Read a zero-based logical ordinal without holding a tensor borrow across MIR callbacks.
    /// Snapshot the layout, not the shared backing. `Ok(None)` means no resolved cell;
    /// `Some(Nil)` is an optional edge payload, not a missing read.
    ///
    /// # Errors
    ///
    /// Propagates residency/download, edge mapping, and callback failures.
    pub(crate) fn tensor_read_at(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        logical_index: usize,
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        let snapshot = tensor.borrow().clone();
        if !tensor_has_custom_edge(&snapshot) {
            return match snapshot.value_at(logical_index) {
                Some(value) => Ok(Some(value)),
                None => snapshot.take_residency_error().map_or(Ok(None), Err),
            };
        }
        let Some(coordinate) = snapshot.logical_coordinates(logical_index) else {
            return Ok(None);
        };
        self.tensor_read_edge_chain(&snapshot, snapshot.edge_ops.len(), &coordinate, span)
    }

    /// Undo views/shifts newest-first to reach the base layout. Optional edge misses yield
    /// `Some(Nil)`; other failures yield None/errors. Custom remap/transform calls reenter MIR.
    fn tensor_read_edge_chain(
        &mut self,
        tensor: &TensorValue,
        operation_count: usize,
        coordinate: &[usize],
        span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        if operation_count == 0 {
            let base = tensor
                .edge_base
                .as_ref()
                .ok_or_else(|| RunnerError::internal(span, "tensor edge base layout is missing"))?;
            let physical = TensorValue::physical_offset_in_layout(
                coordinate,
                &base.shape,
                &base.strides,
                base.offset,
            )
            .ok_or_else(|| RunnerError::internal(span, "tensor edge base offset is invalid"))?;
            return match tensor.read_physical(physical) {
                Some(value) => Ok(Some(value)),
                None => tensor.take_residency_error().map_or(Ok(None), Err),
            };
        }
        let operation = tensor
            .edge_ops
            .get(operation_count - 1)
            .ok_or_else(|| RunnerError::internal(span, "tensor edge operation is missing"))?;
        match operation {
            TensorEdgeOp::View {
                input_shape,
                output_shape,
                inverse,
            } => {
                if !coordinate_fits(coordinate, output_shape) {
                    return Ok(None);
                }
                let mapped =
                    inverse_view_coordinate(coordinate, input_shape, output_shape, inverse)
                        .ok_or_else(|| {
                            RunnerError::internal(span, "tensor edge view mapping is invalid")
                        })?;
                self.tensor_read_edge_chain(tensor, operation_count - 1, &mapped, span)
            }
            TensorEdgeOp::Shift {
                input_shape,
                descriptor,
            } => {
                let extents = tensor_extents(input_shape, span)?;
                let coordinate = coordinates_as_i128(coordinate, span)?;
                match &descriptor.resolution {
                    TensorEdgeResolution::Optional => {
                        let Some(mapped) = super::tensor_edge::resolve_optional(
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                        ) else {
                            return Ok(Some(Value::Nil));
                        };
                        self.tensor_read_edge_chain(tensor, operation_count - 1, &mapped, span)
                    }
                    TensorEdgeResolution::Builtin(policy) => {
                        let Some(mapped) = super::tensor_edge::resolve_builtin(
                            *policy,
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                        ) else {
                            return Ok(None);
                        };
                        self.tensor_read_edge_chain(tensor, operation_count - 1, &mapped, span)
                    }
                    TensorEdgeResolution::Custom(policy) => {
                        let receiver = Value::Struct(
                            policy.policy_def,
                            Rc::new(RefCell::new(FxHashMap::default())),
                        );
                        let runner = RefCell::new(self);
                        let result = resolve_custom_value(
                            &coordinate,
                            &descriptor.shift,
                            &extents,
                            |displaced| {
                                let value = runner.borrow_mut().invoke_runtime_values(
                                    policy.remap,
                                    vec![receiver.clone(), vector_of_i64(displaced)],
                                    span,
                                )?;
                                vector_to_i64(&value, span)
                            },
                            |mapped| {
                                runner
                                    .borrow_mut()
                                    .tensor_read_edge_chain(
                                        tensor,
                                        operation_count - 1,
                                        mapped,
                                        span,
                                    )?
                                    .ok_or_else(|| {
                                        RunnerError::internal(
                                            span,
                                            "resolved tensor edge chain returned no value",
                                        )
                                    })
                            },
                            |displaced, value| {
                                let Some(transform) = policy.transform else {
                                    return Ok(value);
                                };
                                runner.borrow_mut().invoke_runtime_values(
                                    transform,
                                    vec![receiver.clone(), vector_of_i64(displaced), value],
                                    span,
                                )
                            },
                        );
                        result
                            .map(Some)
                            .map_err(|error| custom_edge_error(error, span))
                    }
                }
            }
        }
    }

    /// Collect shallow cell clones in row-major order, executing custom policies. This is not an
    /// atomic snapshot: callbacks can mutate shared backing. Zero extents or empty backing yield no
    /// cells; rank zero with backing yields one.
    ///
    /// # Errors
    ///
    /// Rejects invalid layouts/backings, missing cells, or overflow; propagates residency/callback
    /// errors.
    pub(crate) fn tensor_logical_values(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        let borrow = tensor.borrow();
        if !tensor_has_custom_edge(&borrow) {
            if borrow.has_contiguous_backing_mismatch() {
                return Err(RunnerError::internal(
                    span,
                    "tensor backing-length mismatch",
                ));
            }
            // Only custom callbacks reenter the runner, so ordinary reads can retain the tensor
            // borrow.
            return borrow.logical_values().ok_or_else(|| {
                borrow.host_read_error(|| {
                    RunnerError::internal(span, "tensor logical layout is invalid")
                })
            });
        }
        drop(borrow);
        let snapshot = tensor.borrow().clone();
        let count = snapshot
            .logical_len()
            .ok_or_else(|| RunnerError::internal(span, "tensor logical shape overflows"))?;
        (0..count)
            .map(|index| {
                self.tensor_read_at(tensor, index, span)?.ok_or_else(|| {
                    RunnerError::internal(span, "resolved tensor edge returned no value")
                })
            })
            .collect()
    }

    /// Prepare tensors for display/host use, copying affected containers. Resolved custom edges
    /// materialize; ordinary views stay shared. Closures/environments are not traversed.
    /// Callers must provide acyclic containers; this is not a general deep copy.
    ///
    /// # Errors
    ///
    /// Rejects unresolved shifts in traversed values; propagates materialization/callback errors.
    pub(crate) fn prepare_tensor_escape(
        &mut self,
        value: Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if !value_needs_tensor_escape_preparation(&value) {
            return Ok(value);
        }
        match value {
            Value::Tensor(tensor) => {
                let snapshot = tensor.borrow().clone();
                if snapshot.has_unresolved_edge_shift() {
                    return Err(RunnerError::internal(
                        span,
                        "unresolved shifted tensor cannot cross this boundary",
                    ));
                }
                let data = self.tensor_logical_values(&tensor, span)?;
                tensor_value_kind(data, tensor_kind(&tensor), snapshot.shape, span)
            }
            Value::Array(items) => {
                let items = items.borrow().clone();
                let items = items
                    .into_iter()
                    .map(|item| self.prepare_tensor_escape(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            Value::Tuple(items) => items
                .into_iter()
                .map(|item| self.prepare_tensor_escape(item, span))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Tuple),
            Value::Map(items) => {
                let items = items.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (key, item) in items {
                    prepared.insert(key, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Map(Rc::new(RefCell::new(prepared))))
            }
            Value::Ledger(cell) => {
                // Rebuild prepared ledgers in insertion order, not hash-map order.
                let entries = cell
                    .borrow()
                    .iter()
                    .map(|(key, item)| (key.clone(), item.clone()))
                    .collect::<Vec<_>>();
                let mut prepared = LedgerValue::new();
                for (key, item) in entries {
                    prepared.insert(key, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Ledger(Rc::new(RefCell::new(prepared))))
            }
            Value::Record(fields, order) => {
                let fields = fields.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (field, item) in fields {
                    prepared.insert(field, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Record(Rc::new(RefCell::new(prepared)), order))
            }
            Value::Struct(def, fields) => {
                let fields = fields.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (field, item) in fields {
                    prepared.insert(field, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::Struct(def, Rc::new(RefCell::new(prepared))))
            }
            Value::EnumVariant(def, fields) => {
                let fields = fields.borrow().clone();
                let mut prepared = FxHashMap::default();
                for (field, item) in fields {
                    prepared.insert(field, self.prepare_tensor_escape(item, span)?);
                }
                Ok(Value::EnumVariant(def, Rc::new(RefCell::new(prepared))))
            }
            Value::SharedCell(cell) => {
                let value = cell.borrow().clone();
                Ok(Value::SharedCell(Rc::new(RefCell::new(
                    self.prepare_tensor_escape(value, span)?,
                ))))
            }
            Value::Vector(items) => {
                let items = items.borrow().clone();
                let items = items
                    .into_iter()
                    .map(|item| self.prepare_tensor_escape(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Vector(Rc::new(RefCell::new(items))))
            }
            Value::Matrix(matrix) => {
                let mut matrix = matrix.borrow().clone();
                let values = std::mem::take(&mut matrix.data)
                    .into_iter()
                    .map(|item| self.prepare_tensor_escape(item, span))
                    .collect::<Result<Vec<_>, _>>()?;
                matrix.data = values;
                Ok(Value::Matrix(Rc::new(RefCell::new(matrix))))
            }
            other => Ok(other),
        }
    }

    /// Share a positive-step axis-zero slice with clamped bounds; rank-zero/layout overflow fails.
    fn tensor_slice(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let (receiver, start, end, step) = match args {
            [receiver, start, end] => (receiver, start, end, 1_usize),
            [receiver, start, end, step] => {
                let step = self.eval_operand(step, span)?.as_index(span)?;
                (receiver, start, end, step)
            }
            _ => return Err(RunnerError::internal(span, "tensor slice arity")),
        };
        if step == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor slice step must be positive",
            ));
        }
        let tensor = self.tensor_arg(receiver, span)?;
        let start = self.eval_operand(start, span)?.as_index(span)?;
        let end = self.eval_operand(end, span)?.as_index(span)?;
        let borrow = tensor.borrow();
        let axis = borrow
            .shape
            .first()
            .copied()
            .and_then(|dimension| usize::try_from(dimension.max(0)).ok())
            .unwrap_or(0);
        let end = end.min(axis);
        let start = start.min(end);
        let Some(first_stride) = borrow.strides.first().copied() else {
            return Err(RunnerError::internal(
                span,
                "tensor slice requires rank at least one",
            ));
        };
        let length = if start == end {
            0
        } else {
            end.checked_sub(start)
                .and_then(|extent| extent.checked_add(step - 1))
                .map(|extent| extent / step)
                .ok_or_else(|| RunnerError::internal(span, "tensor slice shape overflow"))?
        };
        let mut shape = borrow.shape.clone();
        shape[0] = i64::try_from(length)
            .map_err(|_| RunnerError::internal(span, "tensor slice shape overflow"))?;
        let step_size = step;
        let step = isize::try_from(step_size)
            .map_err(|_| RunnerError::internal(span, "tensor slice step overflow"))?;
        let offset =
            if length == 0 {
                borrow.offset
            } else {
                let start = isize::try_from(start)
                    .map_err(|_| RunnerError::internal(span, "tensor slice offset overflow"))?;
                borrow
                    .offset
                    .checked_add(start.checked_mul(first_stride).ok_or_else(|| {
                        RunnerError::internal(span, "tensor slice offset overflow")
                    })?)
                    .ok_or_else(|| RunnerError::internal(span, "tensor slice offset overflow"))?
            };
        let mut strides = borrow.strides.clone();
        strides[0] = first_stride
            .checked_mul(step)
            .ok_or_else(|| RunnerError::internal(span, "tensor slice stride overflow"))?;
        let mut view = borrow.logical_view(shape, strides, offset).ok_or_else(|| {
            RunnerError::internal(span, "tensor slice view exceeds backing storage")
        })?;
        view.push_edge_view(
            borrow.shape.clone(),
            TensorInverseMap::SliceAxis0 {
                start,
                step: step_size,
            },
        );
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Make a strided view from `[receiver, starts, ends, steps, keeps, inclusives]`. All lists
    /// must match rank, steps must be positive, and bounds must be in range; unlike axis-zero
    /// slicing, bounds are not clamped. False keep flags remove axes. No edge inverse-map entry is
    /// added.
    fn tensor_slice_nd(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, starts, ends, steps, keeps, inclusives] = args else {
            return Err(RunnerError::internal(span, "tensor slice-nd arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let starts = self.index_cells_arg(starts, span, ERR_ACCIPE_INVALID_INDEX)?;
        let ends = self.index_cells_arg(ends, span, ERR_ACCIPE_INVALID_INDEX)?;
        let steps = self.index_cells_arg(steps, span, ERR_ACCIPE_INVALID_INDEX)?;
        let keeps = self.bivalens_arg(keeps, span)?;
        let inclusives = self.bivalens_arg(inclusives, span)?;
        let starts = Self::index_cells_i64(&starts, span)?;
        let ends = Self::index_cells_i64(&ends, span)?;
        let steps = Self::index_cells_i64(&steps, span)?;
        let borrow = tensor.borrow();
        let rank = borrow.shape.len();
        if starts.len() != rank
            || ends.len() != rank
            || steps.len() != rank
            || keeps.len() != rank
            || inclusives.len() != rank
        {
            return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
        }
        let mut shape = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        let mut offset = borrow.offset;
        for axis in 0..rank {
            let step = steps[axis];
            if step < 1 {
                return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
            }
            let end_eff = ends[axis]
                .checked_add(i64::from(inclusives[axis]))
                .ok_or_else(|| RunnerError::internal(span, "tensor slice-nd shape overflow"))?;
            let start = starts[axis];
            if start > end_eff || end_eff > borrow.shape[axis] {
                return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
            }
            if !keeps[axis] && start >= borrow.shape[axis] {
                return Err(RunnerError::internal(span, ERR_ACCIPE_INVALID_INDEX));
            }
            let step_stride = isize::try_from(step)
                .map_err(|_| RunnerError::internal(span, "tensor slice-nd stride overflow"))?;
            let axis_stride = borrow.strides[axis];
            offset = offset
                .checked_add(
                    isize::try_from(start)
                        .map_err(|_| {
                            RunnerError::internal(span, "tensor slice-nd offset overflow")
                        })?
                        .checked_mul(axis_stride)
                        .ok_or_else(|| {
                            RunnerError::internal(span, "tensor slice-nd stride overflow")
                        })?,
                )
                .ok_or_else(|| RunnerError::internal(span, "tensor slice-nd offset overflow"))?;
            if keeps[axis] {
                let extent = usize::try_from(end_eff - start)
                    .map_err(|_| RunnerError::internal(span, "tensor slice-nd shape overflow"))?
                    .div_ceil(usize::try_from(step).map_err(|_| {
                        RunnerError::internal(span, "tensor slice-nd shape overflow")
                    })?);
                shape.push(
                    i64::try_from(extent).map_err(|_| {
                        RunnerError::internal(span, "tensor slice-nd shape overflow")
                    })?,
                );
                strides.push(axis_stride.checked_mul(step_stride).ok_or_else(|| {
                    RunnerError::internal(span, "tensor slice-nd stride overflow")
                })?);
            }
        }
        let view = borrow.logical_view(shape, strides, offset).ok_or_else(|| {
            RunnerError::internal(span, "tensor slice-nd view exceeds backing storage")
        })?;
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    /// Require an array of Bool slice flags.
    fn bivalens_arg(&mut self, operand: &MirOperand, span: Span) -> Result<Vec<bool>, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        let Value::Array(cell) = &value else {
            return Err(RunnerError::internal(
                span,
                format!("tensor slice-nd lista argument type mismatch: {value:?}"),
            ));
        };
        cell.borrow()
            .iter()
            .map(|element| match element {
                Value::Bool(flag) => Ok(*flag),
                other => Err(RunnerError::internal(
                    span,
                    format!("tensor slice-nd lista argument type mismatch: {other:?}"),
                )),
            })
            .collect()
    }

    /// Lift across list/queue/stack cells with scalar broadcast. Live lengths must agree; bounded
    /// mismatches have a recoverable issue. `lift_element` applies the declared element store.
    fn array_lift(
        &mut self,
        args: &[MirOperand],
        span: Span,
        op: MirLiftOp,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let label = lista_label(op);
        let operands = args
            .iter()
            .map(|arg| self.eval_operand(arg, span))
            .collect::<Result<Vec<_>, _>>()?;
        if operands.len() != op.arity() {
            return Err(RunnerError::internal(span, format!("{label} arity")));
        }
        let (element_ty, bounded) = match self.types.get(return_ty.semantic_id()) {
            Type::Array(element)
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. } => (*element, false),
            Type::BoundedArray { element, .. } | Type::RangedArray { element, .. } => {
                (*element, true)
            }
            _ => {
                return Err(RunnerError::internal(
                    span,
                    format!("{label} result type mismatch"),
                ));
            }
        };
        // Pair live lengths, not capacities; bounded mismatches have a distinct recoverable issue.
        let mut length: Option<usize> = None;
        for operand in &operands {
            let Value::Array(cell) = operand else {
                continue;
            };
            let len = cell.borrow().len();
            if length.is_some_and(|seen| seen != len) {
                return Err(RunnerError::internal_with_issue(
                    span,
                    format!("{label} length mismatch"),
                    if bounded {
                        RUNNER_BOUNDED_LISTA_LENGTH_MISMATCH
                    } else {
                        RUNNER_LISTA_LENGTH_MISMATCH
                    },
                ));
            }
            length = Some(len);
        }
        let Some(length) = length else {
            return Err(RunnerError::internal(
                span,
                format!("{label} operand type mismatch"),
            ));
        };
        let mut values = Vec::with_capacity(length);
        for index in 0..length {
            let picked = operands
                .iter()
                .map(|operand| match operand {
                    Value::Array(cell) => cell.borrow()[index].clone(),
                    scalar => scalar.clone(),
                })
                .collect::<Vec<_>>();
            values.push(self.lift_element(op, &picked, Some(element_ty), span)?);
        }
        Ok(array_value(values))
    }

    /// Apply a width-aware binary helper to equal-length arrays or broadcast scalars. Unlike
    /// `array_lift`, this does not apply element stores; length mismatch uses the list issue.
    fn array_elementwise(
        &mut self,
        args: &[MirOperand],
        span: Span,
        label: &'static str,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, format!("{label} arity")));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        let element_ty = match self.types.get(return_ty.semantic_id()) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Queue(element)
            | Type::BoundedQueue { element, .. }
            | Type::Stack(element)
            | Type::BoundedStack { element, .. } => *element,
            _ => {
                return Err(RunnerError::internal(
                    span,
                    format!("{label} result type mismatch"),
                ));
            }
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, element_ty)
            .unwrap_or(NumericWidth::I64);
        match (&left, &right) {
            (Value::Array(left), Value::Array(right)) => {
                let left = left.borrow();
                let right = right.borrow();
                if left.len() != right.len() {
                    return Err(RunnerError::internal_with_issue(
                        span,
                        format!("{label} length mismatch"),
                        RUNNER_LISTA_LENGTH_MISMATCH,
                    ));
                }
                let values = left
                    .iter()
                    .zip(right.iter())
                    .map(|(left, right)| op(left, right, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(array_value(values))
            }
            (Value::Array(left), scalar) => {
                let left = left.borrow();
                let values = left
                    .iter()
                    .map(|left| op(left, scalar, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(array_value(values))
            }
            (scalar, Value::Array(right)) => {
                let right = right.borrow();
                let values = right
                    .iter()
                    .map(|right| op(scalar, right, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(array_value(values))
            }
            _ => Err(RunnerError::internal(
                span,
                format!("{label} operand type mismatch"),
            )),
        }
    }

    /// Delegate binary tensor/scalar arithmetic with the result element type.
    fn tensor_elementwise_or_scalar(
        &mut self,
        args: &[MirOperand],
        span: Span,
        label: &'static str,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let element = self.tensor_element_type(return_ty);
        self.tensor_elementwise_exact(args, span, label, op, element)
    }

    /// Get a direct tensor/matrix element; no alias peeling. Other forms yield `None`.
    fn tensor_element_type(&self, ty: MirType) -> Option<TypeId> {
        match self.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) | Type::Matrix(element, _) => Some(*element),
            _ => None,
        }
    }

    /// Apply a binary helper at I64 width, then store tensor results under the optional element
    /// type. Tensor pairs require equal shapes or one leading-axis rank extension; scalar pairs
    /// return without tensor storage. Scalar broadcast on an empty tensor triggers a debug
    /// assertion.
    fn tensor_elementwise_exact(
        &mut self,
        args: &[MirOperand],
        span: Span,
        label: &'static str,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        element: Option<TypeId>,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, format!("{label} arity")));
        };
        let left_val = self.eval_operand(left, span)?;
        let right_val = self.eval_operand(right, span)?;
        let width = NumericWidth::I64;
        match (&left_val, &right_val) {
            (Value::Tensor(l_cell), Value::Tensor(r_cell)) => {
                let left_shape = l_cell.borrow().shape.clone();
                let right_shape = r_cell.borrow().shape.clone();
                let left_data = self.tensor_logical_values(l_cell, span)?;
                let right_data = self.tensor_logical_values(r_cell, span)?;
                if left_shape != right_shape {
                    // Only one leading-axis rank extension is supported; other unequal shapes fail
                    // closed.
                    let (higher_is_left, higher_shape, lower_shape, higher_data, lower_data) =
                        if left_shape.len() >= right_shape.len() {
                            (true, &left_shape, &right_shape, &left_data, &right_data)
                        } else {
                            (false, &right_shape, &left_shape, &right_data, &left_data)
                        };
                    if higher_shape.len() != lower_shape.len() + 1
                        || lower_shape != &higher_shape[1..]
                    {
                        return Err(RunnerError::internal_with_issue(
                            span,
                            format!(
                                "{label} tensor-tensor shape pair {left_shape:?} + {right_shape:?} is neither same-shape nor a rank-extension broadcast"
                            ),
                            "runner_tensor_tensor_broadcast_unsupported",
                        ));
                    }
                    let rows: usize = usize::try_from(higher_shape[0].max(0)).map_err(|_| {
                        RunnerError::internal(span, format!("{label} broadcast row overflow"))
                    })?;
                    // Index the repeated lower-rank row without cloning it; subtraction needs
                    // original operand order.
                    if lower_data.is_empty() {
                        if !higher_data.is_empty() {
                            return Err(RunnerError::internal(
                                span,
                                format!("{label} backing-length mismatch"),
                            ));
                        }
                        return tensor_value_typed(
                            self.types,
                            Vec::new(),
                            element,
                            higher_shape.clone(),
                            span,
                        );
                    }
                    let expected = rows.saturating_mul(lower_data.len());
                    if higher_data.len() != expected {
                        return Err(RunnerError::internal(
                            span,
                            format!("{label} backing-length mismatch"),
                        ));
                    }
                    let data = (0..higher_data.len())
                        .map(|index| {
                            let lower = &lower_data[index % lower_data.len()];
                            if higher_is_left {
                                op(&higher_data[index], lower, width, span)
                            } else {
                                op(lower, &higher_data[index], width, span)
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let data = self.store_computed_cells(element, data, span)?;
                    return tensor_value_typed(
                        self.types,
                        data,
                        element,
                        higher_shape.clone(),
                        span,
                    );
                }
                // Reject unequal lengths rather than let zip silently truncate.
                if left_data.len() != right_data.len() {
                    return Err(RunnerError::internal(
                        span,
                        format!("{label} backing-length mismatch"),
                    ));
                }
                let data = left_data
                    .iter()
                    .zip(right_data.iter())
                    .map(|(a, b)| op(a, b, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let data = self.store_computed_cells(element, data, span)?;
                tensor_value_typed(self.types, data, element, left_shape, span)
            }
            (Value::Tensor(cell), scalar) => {
                let shape = cell.borrow().shape.clone();
                let values = self.tensor_logical_values(cell, span)?;
                debug_assert!(!values.is_empty(), "{label} broadcast on empty tensor");
                let data = values
                    .iter()
                    .map(|elem| op(elem, scalar, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let data = self.store_computed_cells(element, data, span)?;
                tensor_value_typed(self.types, data, element, shape, span)
            }
            (scalar, Value::Tensor(cell)) => {
                let shape = cell.borrow().shape.clone();
                let values = self.tensor_logical_values(cell, span)?;
                debug_assert!(!values.is_empty(), "{label} broadcast on empty tensor");
                let data = values
                    .iter()
                    .map(|elem| op(scalar, elem, width, span))
                    .collect::<Result<Vec<_>, _>>()?;
                let data = self.store_computed_cells(element, data, span)?;
                tensor_value_typed(self.types, data, element, shape, span)
            }
            _ => op(&left_val, &right_val, width, span),
        }
    }

    /// Average logical cells in f64; empty input yields NaN.
    fn tensor_mean(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor mean arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut sum = 0.0;
        for value in &values {
            sum += numeric_as_f64(value, span)?;
        }
        Ok(Value::Float(sum / values.len() as f64))
    }

    /// Return dimension count, not element count.
    fn tensor_rank(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor rank arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        Ok(Value::Int(tensor.borrow().shape.len() as i64))
    }

    /// Compute the Euclidean norm in f64. Float storage/boxed float cells return Float; U64 storage
    /// casts to `UInt`, and other integer storage casts to Int, potentially truncating the norm.
    fn tensor_norm(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor norm arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let kind = tensor_kind(&tensor);
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut sum = 0.0;
        for value in &values {
            let x = numeric_as_f64(value, span)?;
            sum += x * x;
        }
        let norm = sum.sqrt();
        if matches!(kind, Some(DenseKind::F32 | DenseKind::F64))
            || (kind.is_none() && values.iter().any(|v| matches!(v, Value::Float(_))))
        {
            return Ok(Value::Float(norm));
        }
        Ok(match kind {
            Some(DenseKind::U64) => Value::UInt(norm as u64),
            _ => Value::Int(norm as i64),
        })
    }

    /// Fold in f64; empty inputs yield the supplied identity or `Nil`.
    fn tensor_extremum(
        &mut self,
        args: &[MirOperand],
        span: Span,
        op: fn(f64, f64) -> f64,
        label: &str,
    ) -> Result<Value, RunnerError> {
        let Some(receiver) = args.first() else {
            return Err(RunnerError::internal(span, format!("tensor {label} arity")));
        };
        if args.len() > 2 {
            return Err(RunnerError::internal(span, format!("tensor {label} arity")));
        }
        let identity = if let Some(identity) = args.get(1) {
            Some(numeric_as_f64(&self.eval_operand(identity, span)?, span)?)
        } else {
            None
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut values = values.iter();
        let Some(first) = values.next() else {
            return Ok(match identity {
                Some(identity) => Value::Float(identity),
                None => Value::Nil,
            });
        };
        let mut result = numeric_as_f64(first, span)?;
        for value in values {
            result = op(result, numeric_as_f64(value, span)?);
        }
        Ok(Value::Float(result))
    }

    /// Map logical cells into a fresh same-shape tensor; retain backing kind only if lossless.
    ///
    /// # Errors
    ///
    /// Propagates read, mapping, and construction errors.
    pub(super) fn map_tensor_unary(
        &mut self,
        tensor: &Rc<RefCell<TensorValue>>,
        span: Span,
        op: &mut dyn FnMut(&Value) -> Result<Value, RunnerError>,
    ) -> Result<Value, RunnerError> {
        let shape = tensor.borrow().shape.clone();
        let values = self.tensor_logical_values(tensor, span)?;
        let data = values.iter().map(&mut *op).collect::<Result<Vec<_>, _>>()?;
        tensor_value_kind(data, tensor_kind(tensor), shape, span)
    }

    /// Negate Int/Float cells; other carriers fail. `i64::MIN` can panic with overflow checks
    /// enabled.
    fn tensor_neg(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor neg arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        self.map_tensor_unary(&tensor, span, &mut |v| {
            Ok(match v {
                Value::Int(n) => Value::Int(-n),
                Value::Float(f) => Value::Float(-f),
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        "tensor neg element type mismatch",
                    ));
                }
            })
        })
    }

    /// Map host float math, or exact integer abs, across logical cells. Float results round at the
    /// result element width; each cell then passes through the declared element's store policy.
    /// Unsupported carriers and integer overflow return errors; float domain misses yield NaN.
    fn tensor_math(
        &mut self,
        function: MirMathFunction,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor math arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let element = self.tensor_element_type(return_ty);
        let width =
            element.and_then(|element| self.prepared.width_facts.effective(self.types, element));
        let int_width = width.unwrap_or(NumericWidth::I64);
        let float_width = width
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        let shape = tensor.borrow().shape.clone();
        let values = self.tensor_logical_values(&tensor, span)?;
        let mut data = Vec::with_capacity(values.len());
        for value in &values {
            let mapped = match value {
                Value::Float(number) => Value::Float(round_float(
                    apply_math_function(function, *number),
                    float_width,
                )),
                Value::Int(_) | Value::UInt(_) if function == MirMathFunction::Abs => {
                    let exact = super::exact_int::int_value(value)
                        .ok_or_else(|| RunnerError::internal(span, "tensor abs element"))?
                        .abs();
                    super::exact_int::exact_carrier(exact, int_width)
                        .ok_or_else(|| RunnerError::internal(span, NUMERUS_OVERFLOW))?
                }
                _ => {
                    return Err(RunnerError::internal(
                        span,
                        format!("tensor {} element type mismatch", function.name()),
                    ));
                }
            };
            data.push(match element {
                Some(element) => self.store_tensor_element(element, mapped, span)?,
                None => mapped,
            });
        }
        tensor_value_typed(self.types, data, element, shape, span)
    }

    /// Apply host f64 math, rounding to declared width; domain misses yield NaN.
    fn scalar_math(
        &mut self,
        function: MirMathFunction,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "scalar math arity"));
        };
        let number = match self.eval_operand(receiver, span)? {
            Value::Float(number) => number,
            Value::Int(number) => number as f64,
            Value::UInt(number) => number as f64,
            _ => {
                return Err(RunnerError::internal(
                    span,
                    format!("scalar {} receiver type mismatch", function.name()),
                ));
            }
        };
        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .filter(|width| width.is_float())
            .unwrap_or(NumericWidth::F64);
        Ok(Value::Float(round_float(
            apply_math_function(function, number),
            width,
        )))
    }

    /// Map runner GELU over Float cells; retain shape/compatible backing kind.
    fn tensor_gelu(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor gelu arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        self.map_tensor_unary(&tensor, span, &mut |v| match v {
            Value::Float(f) => Ok(Value::Float(gelu_f64(*f))),
            _ => Err(RunnerError::internal(
                span,
                "tensor gelu element type mismatch",
            )),
        })
    }

    /// Map Int/Float cells to max with zero; reject other carriers.
    fn tensor_relu(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor relu arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        self.map_tensor_unary(&tensor, span, &mut |v| match v {
            Value::Float(f) => Ok(Value::Float(f.max(0.0))),
            Value::Int(i) => Ok(Value::Int((*i).max(0))),
            _ => Err(RunnerError::internal(
                span,
                "tensor relu element type mismatch",
            )),
        })
    }

    /// Normalize each last-axis row; requires positive extents and rank at least one. Leading axes
    /// form batches.
    fn tensor_softmax(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "tensor softmax arity"));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = tensor.borrow().shape.clone();

        if shape.is_empty() {
            return Err(RunnerError::internal(
                span,
                "tensor softmax requires non-empty tensor",
            ));
        }
        if shape.contains(&0) {
            return Err(RunnerError::internal(
                span,
                "tensor softmax requires all dimensions to be positive",
            ));
        }

        let rank = shape.len();
        let last_dim = shape[rank - 1] as usize;
        let values = self.tensor_logical_values(&tensor, span)?;
        let batch = values.len() / last_dim;

        let mut out_data = Vec::with_capacity(values.len());
        for b in 0..batch {
            let base = b * last_dim;
            let row = row_softmax(&values, base, last_dim, RowSoftmaxAccess::Safe, span)?;
            out_data.extend(row.into_iter().map(Value::Float));
        }
        tensor_value_kind(out_data, tensor_kind(&tensor), shape, span)
    }

    /// Normalize positive rank-two rows through the diagonal; later columns are zero.
    fn tensor_causal_masked_softmax(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(
                span,
                "tensor causal masked softmax arity",
            ));
        };
        let tensor = self.tensor_arg(receiver, span)?;
        let shape = tensor.borrow().shape.clone();
        let [rows, cols] = shape.as_slice() else {
            return Err(RunnerError::internal(
                span,
                "tensor causal masked softmax requires a rank-2 tensor",
            ));
        };
        if *rows <= 0 || *cols <= 0 {
            return Err(RunnerError::internal(
                span,
                "tensor causal masked softmax requires positive dimensions",
            ));
        }
        let (rows, cols) = (*rows as usize, *cols as usize);

        let values = self.tensor_logical_values(&tensor, span)?;
        let mut out_data = Vec::with_capacity(values.len());
        for row_index in 0..rows {
            let visible = (row_index + 1).min(cols);
            let row = row_softmax(
                &values,
                row_index * cols,
                visible,
                RowSoftmaxAccess::Safe,
                span,
            )?;
            out_data.extend(row.into_iter().map(Value::Float));
            for _ in visible..cols {
                out_data.push(Value::Float(0.0));
            }
        }
        tensor_value_kind(out_data, tensor_kind(&tensor), shape, span)
    }

    /// Return `-sum(target * ln(softmax(logits) + 1e-7)) / batch` as Float. Inputs must have the
    /// same positive rank-one/two shape. A vector is one batch; a matrix has one batch per row, so
    /// normalization is by rows, not classes.
    fn tensor_crux_entropia(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [logits, targets] = args else {
            return Err(RunnerError::internal(span, "tensor crux_entropia arity"));
        };
        let logits = self.tensor_arg(logits, span)?;
        let targets = self.tensor_arg(targets, span)?;
        let logits_shape = logits.borrow().shape.clone();
        let targets_shape = targets.borrow().shape.clone();

        let shape = &logits_shape;
        if shape.is_empty() {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia requires non-empty tensor",
            ));
        }
        if shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia requires rank-1 or rank-2 tensor",
            ));
        }
        if shape.contains(&0) {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia requires all dimensions to be positive",
            ));
        }
        if logits_shape != targets_shape {
            return Err(RunnerError::internal(
                span,
                "tensor crux_entropia shape mismatch",
            ));
        }

        let rank = shape.len();
        let last_dim = shape[rank - 1] as usize;
        let logits_values = self.tensor_logical_values(&logits, span)?;
        let target_values = self.tensor_logical_values(&targets, span)?;
        let batch = logits_values.len() / last_dim;
        let eps = 1e-7_f64;

        let mut total_loss = 0.0_f64;
        for b in 0..batch {
            let base = b * last_dim;
            let softmax = row_softmax(
                &logits_values,
                base,
                last_dim,
                RowSoftmaxAccess::Direct,
                span,
            )?;
            let mut row_loss = 0.0_f64;
            for (i, softmax_val) in softmax.iter().enumerate() {
                let target = numeric_as_f64(&target_values[base + i], span)?;
                row_loss -= target * (softmax_val + eps).ln();
            }
            total_loss += row_loss;
        }
        // A vector is one batch; a matrix averages row losses, not class losses.
        Ok(Value::Float(total_loss / batch as f64))
    }

    /// Multiply rank-two to rank-four receivers by rank-two-or-higher arguments whose batch axes
    /// are a receiver prefix; rank-two receivers also accept a vector. Check contracted extents and
    /// logical lengths, read views logically, then apply result element stores to completed cells.
    /// F32 rounding follows dot accumulation rather than each multiply/add.
    fn tensor_matmul(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "tensor matmul arity"));
        };
        // Defer element policy until each dot product has finished.
        let element = self.tensor_element_type(return_ty);
        let left = self.tensor_arg(left, span)?;
        let right = self.tensor_arg(right, span)?;
        let l_shape = left.borrow().shape.clone();
        let r_shape = right.borrow().shape.clone();
        let left_len = left.borrow().logical_len();
        let right_len = right.borrow().logical_len();
        let left_values = self.tensor_logical_values(&left, span)?;
        let right_values = self.tensor_logical_values(&right, span)?;
        if !(2..=4).contains(&l_shape.len()) {
            return Err(RunnerError::internal(span, ERR_MATMUL_RECEIVER_RANK));
        }
        let rhs_rank1 = r_shape.len() == 1 && l_shape.len() == 2;
        if !rhs_rank1 && !(2..=l_shape.len()).contains(&r_shape.len()) {
            return Err(RunnerError::internal(span, ERR_MATMUL_ARGUMENT_RANK));
        }
        let l_batch = &l_shape[..l_shape.len() - 2];
        let r_batch = if rhs_rank1 {
            &[][..]
        } else {
            &r_shape[..r_shape.len() - 2]
        };
        if r_batch.len() > l_batch.len() || l_batch[..r_batch.len()] != *r_batch {
            return Err(RunnerError::internal(span, ERR_MATMUL_INNER_DIMENSION));
        }
        let k_left = l_shape[l_shape.len() - 1];
        let k_right = if rhs_rank1 {
            r_shape[0]
        } else {
            r_shape[r_shape.len() - 2]
        };
        if k_left != k_right {
            return Err(RunnerError::internal(span, ERR_MATMUL_INNER_DIMENSION));
        }
        let m = l_shape[l_shape.len() - 2];
        let n = if rhs_rank1 {
            1
        } else {
            r_shape[r_shape.len() - 1]
        };
        let mut output_shape = l_batch.to_vec();
        if rhs_rank1 {
            output_shape.push(m);
        } else {
            output_shape.extend([m, n]);
        }
        if left_len != Some(left_values.len()) || right_len != Some(right_values.len()) {
            return Err(RunnerError::internal(
                span,
                "matmul tensor layout is invalid",
            ));
        }
        let batch_count = shape_product(l_batch, span)?;
        let rhs_batch_count = shape_product(r_batch, span)?;
        let trailing_repeat = shape_product(&l_batch[r_batch.len()..], span)?;
        let m_usize = dimension_to_usize(m, span)?;
        let k_usize = dimension_to_usize(k_left, span)?;
        let n_usize = dimension_to_usize(n, span)?;
        let left_matrix_len = m_usize
            .checked_mul(k_usize)
            .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))?;
        let right_matrix_len = k_usize
            .checked_mul(n_usize)
            .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))?;
        let mut cells = Vec::with_capacity(
            batch_count
                .checked_mul(m_usize)
                .and_then(|count| count.checked_mul(n_usize))
                .ok_or_else(|| RunnerError::internal(span, "matmul shape overflow"))?,
        );
        for batch in 0..batch_count {
            let rhs_batch = if r_batch.is_empty() {
                0
            } else {
                batch
                    .checked_div(trailing_repeat)
                    .ok_or_else(|| RunnerError::internal(span, "matmul batch shape is empty"))?
            };
            if rhs_batch >= rhs_batch_count {
                return Err(RunnerError::internal(span, ERR_MATMUL_INNER_DIMENSION));
            }
            let left_start = batch
                .checked_mul(left_matrix_len)
                .ok_or_else(|| RunnerError::internal(span, "matmul offset overflow"))?;
            let right_start = rhs_batch
                .checked_mul(right_matrix_len)
                .ok_or_else(|| RunnerError::internal(span, "matmul offset overflow"))?;
            let left_matrix = &left_values[left_start..left_start + left_matrix_len];
            let right_matrix = &right_values[right_start..right_start + right_matrix_len];
            if let (Some(left_f), Some(right_f)) =
                (extract_f64s(left_matrix), extract_f64s(right_matrix))
            {
                cells.extend(
                    matmul_f64(&left_f, &right_f, m, k_left, n)
                        .into_iter()
                        .map(Value::Float),
                );
            } else if let (Some(left_i), Some(right_i)) =
                (extract_i64s(left_matrix), extract_i64s(right_matrix))
            {
                cells.extend(
                    matmul_i64(&left_i, &right_i, m, k_left, n, span)?
                        .into_iter()
                        .map(Value::Int),
                );
            } else if let (Some(left_u), Some(right_u)) =
                (extract_u64s(left_matrix), extract_u64s(right_matrix))
            {
                cells.extend(
                    matmul_u64(&left_u, &right_u, m, k_left, n, span)?
                        .into_iter()
                        .map(Value::UInt),
                );
            } else {
                cells.extend(matmul_values(
                    left_matrix,
                    right_matrix,
                    m,
                    k_left,
                    n,
                    NumericWidth::I64,
                    span,
                )?);
            }
        }
        let mut cells = self.store_computed_cells(element, cells, span)?;
        // Dense F32 results round once after f64 dot accumulation.
        if element.and_then(|element| dense_kind_of_type(self.types, element))
            == Some(DenseKind::F32)
        {
            for cell in &mut cells {
                if let Value::Float(value) = cell {
                    *value = f64::from(*value as f32);
                }
            }
        }
        tensor_value_typed(self.types, cells, element, output_shape, span)
    }

    /// Reduce rank-one/two `[input, axis]`, removing that axis; rank one returns a scalar. Integer
    /// partials use the shared exact range before element stores. Invalid rank/axis fails.
    fn tensor_sum_axis(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        if args.len() != 2 {
            return Err(RunnerError::internal(span, "tensor sum_axis arity"));
        }
        // Choose the finished integer carrier before applying the element store policy.
        let element = self
            .tensor_element_type(return_ty)
            .unwrap_or_else(|| return_ty.semantic_id());
        let element_width = self
            .prepared
            .width_facts
            .effective(self.types, element)
            .unwrap_or(NumericWidth::I64);
        let axis = match &args[1] {
            MirOperand::Constant(MirConstant::Int(i)) => *i,
            other => {
                let v = self.eval_operand(other, span)?;
                match v {
                    Value::Int(i) => i,
                    _ => {
                        return Err(RunnerError::internal(
                            span,
                            "tensor sum_axis axis must be int",
                        ));
                    }
                }
            }
        };
        let input = self.tensor_arg(&args[0], span)?;
        let shape = input.borrow().shape.clone();
        let values = self.tensor_logical_values(&input, span)?;
        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor sum_axis requires rank 1 or 2",
            ));
        }
        let rank = shape.len();
        if axis < 0 || axis as usize >= rank {
            return Err(RunnerError::internal(
                span,
                "tensor sum_axis axis out of range",
            ));
        }
        if rank == 1 {
            let cell: Vec<&Value> = values.iter().collect();
            let sum = sum_axis_cell(&cell, element_width, span)?;
            return self.store_tensor_element(element, sum, span);
        }
        let rows = shape[0] as usize;
        let cols = shape[1] as usize;
        if axis == 0 {
            let mut result = Vec::with_capacity(cols);
            for ci in 0..cols {
                let cell: Vec<&Value> = (0..rows).map(|ri| &values[ri * cols + ci]).collect();
                result.push(sum_axis_cell(&cell, element_width, span)?);
            }
            let result = self.store_tensor_elements(element, result, span)?;
            tensor_value_typed(self.types, result, Some(element), vec![cols as i64], span)
        } else {
            let mut result = Vec::with_capacity(rows);
            for ri in 0..rows {
                let cell: Vec<&Value> = values[ri * cols..(ri + 1) * cols].iter().collect();
                result.push(sum_axis_cell(&cell, element_width, span)?);
            }
            let result = self.store_tensor_elements(element, result, span)?;
            tensor_value_typed(self.types, result, Some(element), vec![rows as i64], span)
        }
    }

    /// Store each cell under element policy, stopping at first failure.
    fn store_tensor_elements(
        &mut self,
        element: TypeId,
        values: Vec<Value>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        values
            .into_iter()
            .map(|value| self.store_tensor_element(element, value, span))
            .collect()
    }

    /// Store the finished buffer before wrapping; `None` preserves cells without typed stores.
    fn store_computed_cells(
        &mut self,
        element: Option<TypeId>,
        data: Vec<Value>,
        span: Span,
    ) -> Result<Vec<Value>, RunnerError> {
        match element {
            Some(element) => self.store_tensor_elements(element, data, span),
            None => Ok(data),
        }
    }

    /// Normalize `[input, axis, epsilon, gamma?, beta?]` over nonempty rank-one/two last axes.
    /// Affine peers must match the axis. Compute centered variance in f64, then apply gamma/beta.
    fn tensor_layernorm(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
    ) -> Result<Value, RunnerError> {
        let n = args.len();
        if !(3..=5).contains(&n) {
            return Err(RunnerError::internal(span, "tensor layernorm arity"));
        }

        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .unwrap_or(NumericWidth::I64);

        // Axis and epsilon can be typed temporaries, not just literal operands.
        let axis = match self.eval_operand(&args[1], span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor layernorm axis must be int, got {other:?}"),
                ));
            }
        };
        let epsilon = match self.eval_operand(&args[2], span)? {
            Value::Float(f) => f,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor layernorm epsilon must be float, got {other:?}"),
                ));
            }
        };

        let input = self.tensor_arg(&args[0], span)?;
        let shape = input.borrow().shape.clone();
        let input_values = self.tensor_logical_values(&input, span)?;

        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm requires rank 1 or 2",
            ));
        }

        let rank = shape.len();
        if axis < 0 || axis as usize >= rank {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm axis out of range",
            ));
        }

        // Only last-axis normalization is implemented.
        if axis as usize != rank - 1 {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm axis must be the last axis (v1)",
            ));
        }

        let total_len = input_values.len();
        if total_len == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor layernorm requires non-empty tensor",
            ));
        }

        let norm_dim = shape[rank - 1] as usize;
        let batch = total_len / norm_dim;

        let (gamma, beta) = match n {
            4 => {
                let gamma = self.tensor_arg(&args[3], span)?;
                require_rank1_extent(
                    &gamma.borrow(),
                    norm_dim,
                    span,
                    "tensor layernorm gamma shape mismatch",
                )?;
                (Some(gamma), None)
            }
            5 => {
                let gamma = self.tensor_arg(&args[3], span)?;
                require_rank1_extent(
                    &gamma.borrow(),
                    norm_dim,
                    span,
                    "tensor layernorm gamma shape mismatch",
                )?;
                let beta = self.tensor_arg(&args[4], span)?;
                require_rank1_extent(
                    &beta.borrow(),
                    norm_dim,
                    span,
                    "tensor layernorm beta shape mismatch",
                )?;
                (Some(gamma), Some(beta))
            }
            _ => (None, None),
        };

        let mut means = vec![0.0f64; batch];
        for (row, mean_slot) in means.iter_mut().enumerate() {
            let mut sum = 0.0f64;
            let base = row * norm_dim;
            for c in 0..norm_dim {
                sum += numeric_as_f64(&input_values[base + c], span)?;
            }
            *mean_slot = sum / norm_dim as f64;
        }

        let mut x_centered = Vec::with_capacity(total_len);
        for (row, mean) in means.iter().enumerate() {
            let base = row * norm_dim;
            for c in 0..norm_dim {
                let val = numeric_as_f64(&input_values[base + c], span)?;
                let centered = val - mean;
                x_centered.push(Value::Float(centered));
            }
        }

        let mut inv_stds = vec![0.0f64; batch];
        for (row, inv_std_slot) in inv_stds.iter_mut().enumerate() {
            let mut sum_sq = 0.0f64;
            let base = row * norm_dim;
            for c in 0..norm_dim {
                let centered = x_centered[base + c].clone();
                let val = numeric_as_f64(&centered, span)?;
                sum_sq += val * val;
            }
            let var = sum_sq / norm_dim as f64;
            *inv_std_slot = 1.0 / (var + epsilon).sqrt();
        }

        let mut normalized = Vec::with_capacity(total_len);
        for (row, istd) in inv_stds.iter().enumerate() {
            let base = row * norm_dim;
            for c in 0..norm_dim {
                let centered = &x_centered[base + c];
                let val = numeric_as_f64(centered, span)?;
                normalized.push(Value::Float(val * istd));
            }
        }

        let output: Vec<Value> = match (gamma, beta) {
            (Some(g), Some(b)) => {
                let gamma_values = self.tensor_logical_values(&g, span)?;
                let beta_values = self.tensor_logical_values(&b, span)?;
                let mut out = Vec::with_capacity(total_len);
                for row in 0..batch {
                    let base = row * norm_dim;
                    for c in 0..norm_dim {
                        let norm = &normalized[base + c];
                        let g_val = &gamma_values[c];
                        let b_val = &beta_values[c];
                        let prod = numeric_mul(norm, g_val, width, span)?;
                        let sum = numeric_add(&prod, b_val, width, span)?;
                        out.push(sum);
                    }
                }
                out
            }
            (Some(g), None) => {
                let gamma_values = self.tensor_logical_values(&g, span)?;
                let mut out = Vec::with_capacity(total_len);
                for row in 0..batch {
                    let base = row * norm_dim;
                    for c in 0..norm_dim {
                        let norm = &normalized[base + c];
                        let g_val = &gamma_values[c];
                        out.push(numeric_mul(norm, g_val, width, span)?);
                    }
                }
                out
            }
            _ => normalized,
        };

        tensor_value_kind(output, tensor_kind(&input), shape, span)
    }

    /// Normalize `[input, axis, epsilon, gamma]` over the last axis of nonempty rank-one/two input.
    /// Gamma must match that axis. Squares sum in f64, but mean and inverse-root scale use f32;
    /// unlike layer normalization, the input mean is not subtracted.
    fn tensor_rms_norm(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [input, axis_arg, eps_arg, gamma_arg] = args else {
            return Err(RunnerError::internal(span, "tensor rms_norm arity"));
        };

        let axis = match self.eval_operand(axis_arg, span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rms_norm axis must be int, got {other:?}"),
                ));
            }
        };
        let epsilon = match self.eval_operand(eps_arg, span)? {
            Value::Float(f) => f,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rms_norm epsilon must be float, got {other:?}"),
                ));
            }
        };

        let input = self.tensor_arg(input, span)?;
        let shape = input.borrow().shape.clone();
        let input_values = self.tensor_logical_values(&input, span)?;

        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm requires rank 1 or 2",
            ));
        }
        let rank = shape.len();
        if axis < 0 || usize::try_from(axis).map_or(true, |a| a >= rank) {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm axis out of range",
            ));
        }
        if usize::try_from(axis).map_or(true, |a| a != rank - 1) {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm axis must be the last axis (v1)",
            ));
        }

        let total_len = input_values.len();
        if total_len == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor rms_norm requires non-empty tensor",
            ));
        }
        let norm_dim = shape[rank - 1] as usize;
        let batch = total_len / norm_dim;

        let gamma = self.tensor_arg(gamma_arg, span)?;
        require_rank1_extent(
            &gamma.borrow(),
            norm_dim,
            span,
            "tensor rms_norm gamma shape mismatch",
        )?;
        let gamma_values = self.tensor_logical_values(&gamma, span)?;

        // The f32 mean and inverse-root roundings are observable between the f64 stages.
        let mut output = Vec::with_capacity(total_len);
        for row in 0..batch {
            let base = row * norm_dim;
            let mut sum_sq = 0.0f64;
            for c in 0..norm_dim {
                let val = numeric_as_f64(&input_values[base + c], span)?;
                sum_sq += val * val;
            }
            let mean = (sum_sq / norm_dim as f64) as f32;
            let eps_f32 = epsilon as f32;
            let scale = f64::from(1.0f32 / (mean + eps_f32).sqrt());
            for c in 0..norm_dim {
                let x = numeric_as_f64(&input_values[base + c], span)?;
                let g = numeric_as_f64(&gamma_values[c], span)?;
                output.push(Value::Float(x * scale * g));
            }
        }
        tensor_value_kind(output, tensor_kind(&input), shape, span)
    }

    /// Rotate `[input, position, dim, table]` using table cosine/sine entries; position is
    /// validated but unused. Dim must be positive, even, and within the last axis. A rank-one/two
    /// input requires table shape `[batch, dim/2, 3]`; `rotate_half` pairs halves instead of adjacent
    /// cells.
    fn tensor_rope(
        &mut self,
        args: &[MirOperand],
        span: Span,
        rotate_half: bool,
    ) -> Result<Value, RunnerError> {
        let [input, pos_arg, dim_arg, table_arg] = args else {
            return Err(RunnerError::internal(span, "tensor rope arity"));
        };
        let _pos = match self.eval_operand(pos_arg, span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rope pos must be int, got {other:?}"),
                ));
            }
        };
        let dim = match self.eval_operand(dim_arg, span)? {
            Value::Int(i) => i,
            other => {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor rope dim must be int, got {other:?}"),
                ));
            }
        };

        let input = self.tensor_arg(input, span)?;
        let shape = input.borrow().shape.clone();
        let input_values = self.tensor_logical_values(&input, span)?;
        if shape.is_empty() || shape.len() > 2 {
            return Err(RunnerError::internal(
                span,
                "tensor rope requires rank 1 or 2",
            ));
        }
        let last_extent = shape[shape.len() - 1] as usize;
        if dim <= 0 || dim % 2 != 0 || usize::try_from(dim).map_or(true, |d| d > last_extent) {
            return Err(RunnerError::internal(
                span,
                format!(
                    "tensor rope dim {dim} must be even and within the last-axis extent {last_extent}"
                ),
            ));
        }
        let batch = input_values.len() / last_extent;
        if batch == 0 {
            return Err(RunnerError::internal(
                span,
                "tensor rope requires non-empty tensor",
            ));
        }

        let table = self.tensor_arg(table_arg, span)?;
        let table_shape = table.borrow().shape.clone();
        let table_values = self.tensor_logical_values(&table, span)?;
        let expected_table_shape = vec![batch as i64, (dim / 2), 3];
        if table_shape != expected_table_shape {
            return Err(RunnerError::internal(
                span,
                format!("tensor rope table shape {table_shape:?} must be {expected_table_shape:?}"),
            ));
        }

        // Each table entry stores angle, cosine, and sine; only cosine/sine are read.
        let half = (dim / 2) as usize;
        let mut output = Vec::with_capacity(input_values.len());
        for row in 0..batch {
            let base = row * last_extent;
            let mut row_data: Vec<Value> = input_values[base..base + last_extent].to_vec();
            for k in 0..half {
                let table_base = (row * half + k) * 3;
                let cos = numeric_as_f64(&table_values[table_base + 1], span)?;
                let sin = numeric_as_f64(&table_values[table_base + 2], span)?;
                let (i0, i1) = if rotate_half {
                    (k, k + half)
                } else {
                    (2 * k, 2 * k + 1)
                };
                let x0 = numeric_as_f64(&row_data[i0], span)?;
                let x1 = numeric_as_f64(&row_data[i1], span)?;
                row_data[i0] = Value::Float(x0 * cos - x1 * sin);
                row_data[i1] = Value::Float(x0 * sin + x1 * cos);
            }
            output.extend(row_data);
        }
        tensor_value_kind(output, tensor_kind(&input), shape, span)
    }

    /// Copy rows of a rank-two table using a rank-one Int ID tensor; preserve ID order/repetition
    /// and reject invalid IDs.
    fn tensor_gather(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [table_arg, ids_arg] = args else {
            return Err(RunnerError::internal(span, "tensor gather arity"));
        };
        let table = self.tensor_arg(table_arg, span)?;
        let shape = table.borrow().shape.clone();
        if shape.len() != 2 {
            return Err(RunnerError::internal(
                span,
                "tensor gather requires a rank-2 table receiver",
            ));
        }
        let rows = shape[0];
        let cols = usize::try_from(shape[1]).unwrap_or(0);
        let ids_tensor = self.tensor_arg(ids_arg, span)?;
        if ids_tensor.borrow().shape.len() != 1 {
            return Err(RunnerError::internal(
                span,
                "tensor gather ids must be a rank-1 tensor",
            ));
        }
        let ids = self.tensor_logical_values(&ids_tensor, span)?;
        let mut indices = Vec::with_capacity(ids.len());
        for value in &ids {
            let Value::Int(id) = value else {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor gather id is not numerus: {value:?}"),
                ));
            };
            if *id < 0 || *id >= rows {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor gather id {id} is out of range for table rows {rows}"),
                ));
            }
            let index = usize::try_from(*id).map_err(|_| {
                RunnerError::internal(
                    span,
                    format!("tensor gather id {id} is out of range for table rows {rows}"),
                )
            })?;
            indices.push(index);
        }
        let table_values = self.tensor_logical_values(&table, span)?;
        let mut output = Vec::with_capacity(indices.len() * cols);
        for index in &indices {
            let base = index * cols;
            output.extend(table_values[base..base + cols].iter().cloned());
        }
        let result_shape = vec![indices.len() as i64, cols as i64];
        tensor_value_kind(output, tensor_kind(&table), result_shape, span)
    }

    /// Accumulate `[ids, updates]` rows into a fresh zero-filled tensor. IDs are rank-one Int
    /// cells; updates are rank two with one row per ID. Destination rows come from the result type;
    /// repeated IDs add in input order and untouched rows remain zero. Arithmetic width and initial
    /// zero follow update backing kind, not the declared result element type.
    fn tensor_scatter_add(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [ids_arg, updates_arg] = args else {
            return Err(RunnerError::internal(span, "tensor scatter-add arity"));
        };
        let ids_tensor = self.tensor_arg(ids_arg, span)?;
        if ids_tensor.borrow().shape.len() != 1 {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add ids must be a rank-1 tensor",
            ));
        }
        let updates = self.tensor_arg(updates_arg, span)?;
        let updates_shape = updates.borrow().shape.clone();
        if updates_shape.len() != 2 {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add updates must be a rank-2 tensor",
            ));
        }
        let update_rows = usize::try_from(updates_shape[0]).unwrap_or(0);
        let cols = usize::try_from(updates_shape[1]).unwrap_or(0);
        let destination_rows = self.scatter_add_rows(return_ty, span)?;
        let ids = self.tensor_logical_values(&ids_tensor, span)?;
        if ids.len() != update_rows {
            return Err(RunnerError::internal(
                span,
                format!(
                    "tensor scatter-add has {} ids for {update_rows} update rows",
                    ids.len()
                ),
            ));
        }
        let mut indices = Vec::with_capacity(ids.len());
        for value in &ids {
            let Value::Int(id) = value else {
                return Err(RunnerError::internal(
                    span,
                    format!("tensor scatter-add id is not numerus: {value:?}"),
                ));
            };
            if *id < 0 || *id >= destination_rows as i64 {
                return Err(RunnerError::internal(
                    span,
                    format!(
                        "tensor scatter-add id {id} is out of range for destination rows {destination_rows}"
                    ),
                ));
            }
            indices.push(usize::try_from(*id).map_err(|_| {
                RunnerError::internal(
                    span,
                    format!(
                        "tensor scatter-add id {id} is out of range for destination rows {destination_rows}"
                    ),
                )
            })?);
        }
        let kind = tensor_kind(&updates);
        let zero = match kind {
            Some(DenseKind::F32 | DenseKind::F64) => Value::Float(0.0),
            Some(DenseKind::U64) => Value::UInt(0),
            _ => Value::Int(0),
        };
        let add_width = match kind {
            Some(DenseKind::U64) => NumericWidth::U64,
            Some(DenseKind::F32 | DenseKind::F64) => NumericWidth::F64,
            _ => NumericWidth::I64,
        };
        let mut output = vec![zero; destination_rows * cols];
        let update_values = self.tensor_logical_values(&updates, span)?;
        for (row, index) in indices.iter().enumerate() {
            let source = row * cols;
            let target = index * cols;
            for column in 0..cols {
                output[target + column] = numeric_add(
                    &output[target + column],
                    &update_values[source + column],
                    add_width,
                    span,
                )?;
            }
        }
        let result_shape = vec![destination_rows as i64, cols as i64];
        tensor_value_kind(output, kind, result_shape, span)
    }

    /// Require a literal first extent in the result tensor shape tuple.
    fn scatter_add_rows(&self, ty: MirType, span: Span) -> Result<usize, RunnerError> {
        let Type::Tensor(_, shape) = self.types.get(ty.semantic_id()) else {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add result is not a tensor",
            ));
        };
        let IndexExpr::Tuple(dims) = self.types.get_index(*shape) else {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add result shape is not a rank-2 tuple",
            ));
        };
        let Some(IndexExpr::Literal(rows)) = dims.first().map(|dim| self.types.get_index(*dim))
        else {
            return Err(RunnerError::internal(
                span,
                "tensor scatter-add result row count is not a static literal",
            ));
        };
        usize::try_from(*rows).map_err(|_| {
            RunnerError::internal(span, "tensor scatter-add result row count overflows usize")
        })
    }

    /// Share storage with last axes swapped, recording the edge inverse; ranks below two keep
    /// layout.
    fn tensor_transpose(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [tensor] = args else {
            return Err(RunnerError::internal(span, "tensor transpose arity"));
        };
        let tensor = self.tensor_arg(tensor, span)?;
        let borrow = tensor.borrow();
        let input_shape = borrow.shape.clone();
        let mut shape = borrow.shape.clone();
        let mut strides = borrow.strides.clone();
        if shape.len() >= 2 {
            let rank = shape.len();
            shape.swap(rank - 2, rank - 1);
            strides.swap(rank - 2, rank - 1);
        }
        let mut view = borrow
            .logical_view(shape, strides, borrow.offset)
            .ok_or_else(|| RunnerError::internal(span, "tensor transpose view is invalid"))?;
        view.push_edge_view(input_shape, TensorInverseMap::TransposeLastTwo);
        Ok(Value::Tensor(Rc::new(RefCell::new(view))))
    }

    // COLLECTION HELPERS

    /// Recover a literal capacity from a place declaration and supported projections. `None` means
    /// no usable bounded-type witness (including non-place operands or missing metadata), not zero
    /// capacity. Returns an error only when a recovered capacity does not fit usize.
    fn collection_capacity(
        &self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Option<usize>, RunnerError> {
        let MirOperand::Place(place) = operand else {
            return Ok(None);
        };
        let Some(frame) = self.frames.last() else {
            return Ok(None);
        };
        let slots = &frame.slots;
        let mut ty = match &place.base {
            MirPlaceBase::Local(id) => slots.local_ty(*id),
            MirPlaceBase::Temp(id) => slots.temp_ty(*id),
        };
        let Some(mut ty_id) = ty.take() else {
            return Ok(None);
        };
        for projection in &place.projections {
            let mut payload = ty_id;
            loop {
                payload = self.types.peel_access_marker(payload).1;
                match self.types.get(payload) {
                    Type::Alias(_, inner) => payload = *inner,
                    _ => break,
                }
            }
            ty_id = match projection {
                MirProjection::Field(field) => {
                    let def = match self.types.get(payload) {
                        Type::Struct(def) => *def,
                        Type::Applied(base, _) => match self.types.get(*base) {
                            Type::Struct(def) => *def,
                            _ => return Ok(None),
                        },
                        _ => return Ok(None),
                    };
                    let Some(field_ty) = self
                        .context
                        .struct_fields
                        .get(&def)
                        .and_then(|fields| fields.get(field))
                    else {
                        return Ok(None);
                    };
                    field_ty.semantic_id()
                }
                MirProjection::VariantField { variant, field } => {
                    let Some(field_ty) = self
                        .context
                        .variant_fields
                        .get(variant)
                        .and_then(|fields| fields.get(field))
                    else {
                        return Ok(None);
                    };
                    field_ty.semantic_id()
                }
                MirProjection::Index(MirOperand::Constant(MirConstant::Int(position)))
                | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(position)))
                    if let Type::Tuple(parts) = self.types.get(payload) =>
                {
                    let Ok(position) = usize::try_from(*position) else {
                        return Ok(None);
                    };
                    let Some(part) = parts.get(position) else {
                        return Ok(None);
                    };
                    *part
                }
                MirProjection::Index(_) | MirProjection::ProvenIndex(_) => {
                    match radix_mir::ty::index_projection_result_ty(
                        MirType::semantic(payload),
                        self.types,
                    ) {
                        Ok(projected) => projected.semantic_id(),
                        Err(_) => return Ok(None),
                    }
                }
                MirProjection::SharedCell => payload,
                _ => return Ok(None),
            };
        }
        let capacity = match self.types.get(ty_id) {
            Type::BoundedArray { capacity, .. }
            | Type::BoundedQueue { capacity, .. }
            | Type::BoundedStack { capacity, .. }
            | Type::BoundedOcteti { capacity } => *capacity,
            Type::RangedArray {
                max: Some(capacity),
                ..
            } => {
                return usize::try_from(*capacity).map(Some).map_err(|_| {
                    RunnerError::internal(span, "bounded collection capacity does not fit runner")
                });
            }
            _ => return Ok(None),
        };
        let IndexExpr::Literal(capacity) = self.types.get_index(capacity) else {
            return Ok(None);
        };
        usize::try_from(*capacity).map(Some).map_err(|_| {
            RunnerError::internal(span, "bounded collection capacity does not fit runner")
        })
    }

    /// Copy keys/values to an array: map order is unspecified, ledger order is insertion order.
    fn eval_map_snapshot(
        &mut self,
        args: &[MirOperand],
        span: Span,
        values: bool,
    ) -> Result<Value, RunnerError> {
        let label = if values { "values" } else { "keys" };
        let [receiver] = args else {
            return Err(RunnerError::internal(
                span,
                format!("collection {label} arity"),
            ));
        };
        let receiver = self.eval_operand(receiver, span)?;
        match receiver {
            Value::Map(cell) => {
                let mut items = if values {
                    cell.borrow().values().cloned().collect::<Vec<_>>()
                } else {
                    cell.borrow()
                        .keys()
                        .map(MapKey::to_value)
                        .collect::<Vec<_>>()
                };
                // Perturb unspecified map order so snapshots do not accidentally promise hash-table
                // order.
                crate::shuffle::shuffle_unordered(&mut items);
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            Value::Ledger(cell) => {
                // Ledgers promise insertion order, so unordered-map shuffling does not apply.
                let items = if values {
                    cell.borrow().values().cloned().collect::<Vec<_>>()
                } else {
                    cell.borrow()
                        .keys()
                        .map(MapKey::to_value)
                        .collect::<Vec<_>>()
                };
                Ok(Value::Array(Rc::new(RefCell::new(items))))
            }
            _ => Err(RunnerError::internal(
                span,
                format!("{label} receiver is not map or ledger"),
            )),
        }
    }

    /// Read zero-based indices or copied ranges. Text counts Unicode scalars; tensor indices are
    /// flat logical ordinals. Array ranges here mean bytes, not generic list windows. Cursor reads
    /// acknowledge only the current stepped item; they do not resume the source.
    ///
    /// # Errors
    ///
    /// Rejects invalid carriers, missing keys, bounds/windows/steps, and tensor read errors. Tensor
    /// reads use the value-level reader, not MIR custom callbacks.
    ///
    /// # Panics
    ///
    /// A cursor index of `usize::MAX` overflows its step check when overflow checks are enabled.
    pub(crate) fn collection_index(
        receiver: Value,
        index: &Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match receiver {
            Value::Cursor(cursor) => cursor.index(index.as_index(span)?, span),
            Value::Array(cell) => {
                // Array-backed byte values normalize to Octeti windows for later endian conversion.
                if let Some((start, end)) = window_bounds(index, span)? {
                    let bytes = cell
                        .borrow()
                        .iter()
                        .map(|item| byte_from_value(item, span))
                        .collect::<Result<Vec<_>, _>>()?;
                    let Some((start, end)) = window_inside(start, end, bytes.len()) else {
                        return Err(window_failure(
                            RunnerError::internal(span, "list<b8> index out of bounds"),
                            start,
                            end,
                            bytes.len(),
                        ));
                    };
                    let step = window_step(index, span)?;
                    return Ok(Value::Octeti(
                        bytes[start..end].iter().step_by(step).copied().collect(),
                    ));
                }
                let idx = index.as_index(span)?;
                let items = cell.borrow();
                items.get(idx).cloned().ok_or_else(|| {
                    index_failure(
                        RunnerError::internal(span, LIST_INDEX_OUT_OF_BOUNDS),
                        idx,
                        items.len(),
                    )
                })
            }
            // Runtime vector lanes use the same checked bounds diagnostic as lists.
            Value::Vector(lanes) => {
                let idx = index.as_index(span)?;
                let lanes = lanes.borrow();
                lanes.get(idx).cloned().ok_or_else(|| {
                    index_failure(
                        RunnerError::internal(span, LIST_INDEX_OUT_OF_BOUNDS),
                        idx,
                        lanes.len(),
                    )
                })
            }
            Value::Tuple(elems) => {
                let idx = index.as_index(span)?;
                elems.get(idx).cloned().ok_or_else(|| {
                    index_failure(
                        RunnerError::internal(span, "tuple index out of bounds"),
                        idx,
                        elems.len(),
                    )
                })
            }
            Value::Str(text) => {
                // Text windows count Unicode scalars and must be fully in bounds; an empty end
                // window is valid.
                if let Some((start, end)) = window_bounds(index, span)? {
                    let len = text.chars().count();
                    let Some((start, end)) = window_inside(start, end, len) else {
                        return Err(window_failure(
                            RunnerError::internal_with_issue(
                                span,
                                text_window_outside(start, end, len),
                                "runner_text_range_out_of_bounds",
                            ),
                            start,
                            end,
                            len,
                        ));
                    };
                    let step = window_step(index, span)?;
                    let window: String = text
                        .chars()
                        .skip(start)
                        .take(end - start)
                        .step_by(step)
                        .collect();
                    return Ok(Value::Str(window.into()));
                }
                let idx = index.as_index(span)?;
                crate::value::scalar_text_index(&text, idx, span)
                    .map_err(|error| index_failure(error, idx, text.chars().count()))
            }
            Value::Ascii(byte) => {
                let idx = index.as_index(span)?;
                if idx == 0 {
                    Ok(Value::Ascii(byte))
                } else {
                    Err(index_failure(
                        RunnerError::internal(span, TEXT_INDEX_OUT_OF_BOUNDS),
                        idx,
                        1,
                    ))
                }
            }
            Value::Octeti(bytes) => {
                if let Some((start, end)) = window_bounds(index, span)? {
                    let Some((start, end)) = window_inside(start, end, bytes.len()) else {
                        return Err(window_failure(
                            RunnerError::internal(span, "list<b8> index out of bounds"),
                            start,
                            end,
                            bytes.len(),
                        ));
                    };
                    let step = window_step(index, span)?;
                    return Ok(Value::Octeti(
                        bytes[start..end].iter().step_by(step).copied().collect(),
                    ));
                }
                let idx = index.as_index(span)?;
                bytes
                    .get(idx)
                    .map(|byte| Value::Int(i64::from(*byte)))
                    .ok_or_else(|| {
                        index_failure(
                            RunnerError::internal(span, "list<b8> index out of bounds"),
                            idx,
                            bytes.len(),
                        )
                    })
            }
            Value::Map(cell) => {
                let key = index.to_key(span)?;
                cell.borrow()
                    .get(&key)
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, MAP_MISSING_KEY))
            }
            Value::Ledger(cell) => {
                let key = index.to_key(span)?;
                cell.borrow()
                    .get(&key)
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, MAP_MISSING_KEY))
            }
            // This value-level read cannot execute MIR custom edge callbacks.
            Value::Tensor(tensor) => {
                let idx = index.as_index(span)?;
                tensor.borrow().value_at(idx).ok_or_else(|| {
                    tensor.borrow().host_read_error(|| {
                        RunnerError::internal(span, "tensor index out of bounds")
                    })
                })
            }
            _ => Err(RunnerError::internal(span, "index receiver type mismatch")),
        }
    }

    /// Return `Nil` for missing keys or Int-index misses on arrays/text/bytes. Other receivers and
    /// indices keep checked-read behavior; errors are not suppressed generally.
    fn optional_collection_index(
        receiver: Value,
        index: &Value,
        span: Span,
    ) -> Result<Value, RunnerError> {
        if let Value::Map(cell) = &receiver {
            return Ok(cell
                .borrow()
                .get(&index.to_key(span)?)
                .cloned()
                .unwrap_or(Value::Nil));
        }
        if let Value::Ledger(cell) = &receiver {
            return Ok(cell
                .borrow()
                .get(&index.to_key(span)?)
                .cloned()
                .unwrap_or(Value::Nil));
        }
        let optional_index = match index {
            Value::Int(value) if *value >= 0 => Some(*value as usize),
            Value::Int(_) => None,
            _ => return Self::collection_index(receiver, index, span),
        };
        match receiver {
            Value::Array(cell) => Ok(optional_index
                .and_then(|idx| cell.borrow().get(idx).cloned())
                .unwrap_or(Value::Nil)),
            Value::Str(text) => Ok(optional_index
                .and_then(|idx| crate::value::scalar_text_index(&text, idx, span).ok())
                .unwrap_or(Value::Nil)),
            Value::Ascii(byte) => Ok(optional_index
                .and_then(|idx| (idx == 0).then_some(Value::Ascii(byte)))
                .unwrap_or(Value::Nil)),
            Value::Octeti(bytes) => Ok(optional_index
                .and_then(|idx| bytes.get(idx).copied())
                .map_or(Value::Nil, |byte| Value::Int(i64::from(byte)))),
            other => Self::collection_index(other, index, span),
        }
    }

    /// Require a Tensor; return its shared cell without copying backing.
    fn tensor_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Rc<RefCell<TensorValue>>, RunnerError> {
        match self.eval_operand(operand, span)? {
            Value::Tensor(cell) => Ok(cell),
            other => Err(RunnerError::internal(
                span,
                format!("tensor receiver type mismatch: {other:?}"),
            )),
        }
    }

    /// Snapshot Array values shallowly; nested sharing survives.
    fn array_arg(&mut self, operand: &MirOperand, span: Span) -> Result<Vec<Value>, RunnerError> {
        match self.eval_operand(operand, span)? {
            Value::Array(cell) => Ok(cell.borrow().clone()),
            other => Err(RunnerError::internal(
                span,
                format!("tensor lista argument type mismatch: {other:?}"),
            )),
        }
    }

    /// Require non-negative Int dimensions; negatives use the supplied message.
    fn shape_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
        negative_message: &'static str,
    ) -> Result<Vec<i64>, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        let Value::Array(cell) = &value else {
            return Err(RunnerError::internal(
                span,
                format!("tensor lista argument type mismatch: {value:?}"),
            ));
        };
        // Map borrowed cells directly rather than clone the whole Value vector.
        cell.borrow()
            .iter()
            .map(|value| shape_element(value, span, negative_message))
            .collect()
    }

    /// Validate Int index cells like `shape_arg`, retaining the list to avoid an extent allocation.
    fn index_cells_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
        negative_message: &'static str,
    ) -> Result<Rc<RefCell<Vec<Value>>>, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        let Value::Array(cell) = value else {
            return Err(RunnerError::internal(
                span,
                format!("tensor lista argument type mismatch: {value:?}"),
            ));
        };
        for element in cell.borrow().iter() {
            shape_element(element, span, negative_message)?;
        }
        Ok(cell)
    }

    /// Revalidate and copy index cells to i64 coordinates.
    fn index_cells_i64(
        cells: &Rc<RefCell<Vec<Value>>>,
        span: Span,
    ) -> Result<Vec<i64>, RunnerError> {
        cells
            .borrow()
            .iter()
            .map(|value| shape_element(value, span, ERR_ACCIPE_INVALID_INDEX))
            .collect()
    }

    /// Read Int extents; negative dimensions carry `size_lift_negative` and the bad value.
    fn conversion_shape_arg(
        &mut self,
        operand: &MirOperand,
        span: Span,
    ) -> Result<Vec<i64>, RunnerError> {
        self.array_arg(operand, span)?
            .into_iter()
            .map(|value| match value {
                Value::Int(dim) if tensor_dim_non_negative(dim) => Ok(dim),
                Value::Int(dim) => {
                    let mut error = RunnerError::internal_with_issue(
                        span,
                        format!("size lift must be non-negative: {dim}"),
                        "size_lift_negative",
                    );
                    error.args = vec![("value".to_owned(), dim.to_string())];
                    Err(error)
                }
                other => Err(RunnerError::internal(
                    span,
                    format!("tensor shape element is not numerus: {other:?}"),
                )),
            })
            .collect()
    }

    /// Require a representable shape product equal to the backing length. The list-to-tensor
    /// conversion message selects a recoverable conversion error with expected/actual counts; other
    /// mismatches are internal errors.
    fn ensure_tensor_element_count(
        shape: &[i64],
        actual: usize,
        span: Span,
        message: &'static str,
    ) -> Result<(), RunnerError> {
        match tensor_shape_element_count(shape) {
            Some(expected) if expected == actual => Ok(()),
            Some(expected)
                if message
                    == radix_mir::lista_tensor_conversio::LISTA_TO_TENSOR_STRUCTA_COUNT_MSG =>
            {
                // A failed list-to-tensor conversion needs the recoverable code, not an internal
                // reshape error.
                let mut error = RunnerError::conversion_with_issue(
                    span,
                    format!("tensor conversion expected {expected} elements, got {actual}"),
                    crate::RUNNER_CONVERSION_LENGTH_MISMATCH,
                );
                error.args = vec![
                    ("expected".to_owned(), expected.to_string()),
                    ("actual".to_owned(), actual.to_string()),
                ];
                Err(error)
            }
            Some(_) => Err(RunnerError::internal(span, message)),
            None => Err(RunnerError::internal(span, ERR_ELEMENT_COUNT_OVERFLOW)),
        }
    }

    /// Widen Ascii to Str for Textus/Option<Textus> only.
    fn widen_declared_textus(&self, declared: TypeId, value: Value) -> Value {
        let declared = match self.types.get(declared) {
            Type::Option(inner) => *inner,
            _ => declared,
        };
        match value {
            Value::Ascii(byte)
                if matches!(self.types.get(declared), Type::Primitive(Primitive::Textus)) =>
            {
                Value::Str(char::from(byte).to_string().into())
            }
            other => other,
        }
    }

    /// Test array equality, set/map/ledger keys, or text substrings; incompatible carriers fail.
    fn collection_contains(
        receiver: Value,
        needle: Value,
        span: Span,
    ) -> Result<bool, RunnerError> {
        match receiver {
            Value::Array(cell) => Ok(cell.borrow().iter().any(|item| values_equal(item, &needle))),
            Value::Set(cell) => Ok(cell.borrow().contains(&needle.to_key(span)?)),
            Value::Map(cell) => Ok(cell.borrow().contains_key(&needle.to_key(span)?)),
            Value::Ledger(cell) => Ok(cell.borrow().contains_key(&needle.to_key(span)?)),
            text @ (Value::Str(_) | Value::Ascii(_)) => {
                let (Some(text), Some(needle)) = (as_text_str(text), as_text_str(needle)) else {
                    return Err(RunnerError::internal(span, "contains needle is not textus"));
                };
                Ok(text.contains(needle.as_str()))
            }
            _ => Err(RunnerError::internal(
                span,
                "contains receiver type mismatch",
            )),
        }
    }

    /// Return the leftmost-first match or `Nil`; require regex/text carriers.
    fn eval_regex_find(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver, text] = args else {
            return Err(RunnerError::internal(span, "regex inventa arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(span, "inventa receiver is not regex"));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(
                span,
                "inventa argument is not textus",
            ));
        };
        Ok(program
            .find(text.as_str())
            .map_or(Value::Nil, |found| Value::Match(Rc::new(found))))
    }

    /// Return regex matches or split segments in an array.
    fn eval_regex_bulk(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text] = args else {
            return Err(RunnerError::internal(span, "regex bulk operation arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(span, "bulk receiver is not regex"));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(span, "bulk argument is not textus"));
        };
        let items = if matches!(op, MirCollectionOp::RegexFindAll) {
            program
                .find_all(text.as_str())
                .into_iter()
                .map(|found| Value::Match(Rc::new(found)))
                .collect()
        } else {
            program
                .split(text.as_str())
                .into_iter()
                .map(|part| Value::Str(part.into()))
                .collect()
        };
        Ok(Value::Array(Rc::new(RefCell::new(items))))
    }

    /// Replace non-overlapping matches literally, without replacement syntax.
    fn eval_regex_replace(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text, replacement] = args else {
            return Err(RunnerError::internal(span, "regex replace arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(span, "replace receiver is not regex"));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(span, "replace text is not textus"));
        };
        let Some(replacement) = as_text_str(self.eval_operand(replacement, span)?) else {
            return Err(RunnerError::internal(
                span,
                "replace replacement is not textus",
            ));
        };
        Ok(Value::Str(
            program
                .replace_all_literal(text.as_str(), replacement.as_str())
                .into(),
        ))
    }

    /// Reassemble lowered-loop replacements literally; counts must match.
    fn eval_regex_replace_each(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver, text, replacements] = args else {
            return Err(RunnerError::internal(span, "regex replace-each arity"));
        };
        let Value::Regex(program) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(
                span,
                "replace-each receiver is not regex",
            ));
        };
        let Some(text) = as_text_str(self.eval_operand(text, span)?) else {
            return Err(RunnerError::internal(
                span,
                "replace-each text is not textus",
            ));
        };
        let Value::Array(items) = self.eval_operand(replacements, span)? else {
            return Err(RunnerError::internal(
                span,
                "replace-each replacements are not a lista",
            ));
        };
        let mut pieces = Vec::new();
        for item in items.borrow().iter() {
            let Value::Str(piece) = item else {
                return Err(RunnerError::internal(
                    span,
                    "replace-each replacement is not textus",
                ));
            };
            pieces.push(piece.to_string());
        }
        program
            .replace_each(text.as_str(), &pieces)
            .map(|text| Value::Str(text.into()))
            .ok_or_else(|| RunnerError::internal(span, "replace-each count mismatch"))
    }

    /// Read match text/code-point offsets; absent or invalid-index groups yield `Nil`.
    fn eval_match_accessor(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Some(receiver) = args.first() else {
            return Err(RunnerError::internal(span, "match accessor arity"));
        };
        let Value::Match(found) = self.eval_operand(receiver, span)? else {
            return Err(RunnerError::internal(
                span,
                "accessor receiver is not match",
            ));
        };
        let position = |value: usize| {
            i64::try_from(value)
                .map(Value::Int)
                .map_err(|_| RunnerError::internal(span, "match offset exceeds numerus"))
        };
        let optional_text =
            |text: Option<&str>| text.map_or(Value::Nil, |text| Value::Str(text.to_owned().into()));
        match (op, args) {
            (MirCollectionOp::MatchText, [_]) => Ok(Value::Str(found.text.clone().into())),
            (MirCollectionOp::MatchStart, [_]) => position(found.start),
            (MirCollectionOp::MatchEnd, [_]) => position(found.end),
            (MirCollectionOp::MatchGroup, [_, index]) => {
                let index = match self.eval_operand(index, span)? {
                    Value::Int(index) => usize::try_from(index).ok(),
                    Value::UInt(index) => usize::try_from(index).ok(),
                    _ => {
                        return Err(RunnerError::internal(span, "group index is not numerus"));
                    }
                };
                Ok(optional_text(index.and_then(|index| found.group(index))))
            }
            (MirCollectionOp::MatchNamed, [_, name]) => {
                let Some(name) = as_text_str(self.eval_operand(name, span)?) else {
                    return Err(RunnerError::internal(span, "group name is not textus"));
                };
                Ok(optional_text(found.named(name.as_str())))
            }
            _ => Err(RunnerError::internal(span, "match accessor arity")),
        }
    }

    /// Materialize one Char per Unicode scalar in an array, not a lazy cursor.
    fn eval_cord_cursor(&mut self, args: &[MirOperand], span: Span) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "cord cursor arity"));
        };
        let value = self.eval_operand(receiver, span)?;
        let elems = match value {
            Value::Str(text) => text.chars().map(Value::Char).collect(),
            Value::Ascii(byte) => vec![Value::Char(char::from(byte))],
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "cord cursor receiver type mismatch",
                ));
            }
        };
        Ok(Value::Array(Rc::new(RefCell::new(elems))))
    }

    /// Transform Ascii/Str text into Str.
    fn map_str_arg(
        &mut self,
        args: &[MirOperand],
        span: Span,
        f: impl FnOnce(&str) -> String,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "text collection arity"));
        };
        let Some(text) = as_text_str(self.eval_operand(receiver, span)?) else {
            return Err(RunnerError::internal(span, "text receiver is not textus"));
        };
        Ok(Value::Str(f(text.as_str()).into()))
    }

    /// Validate two text carriers and apply a Bool predicate.
    fn str_pair_bool(
        &mut self,
        args: &[MirOperand],
        span: Span,
        f: impl FnOnce(&str, &str) -> bool,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "text pair arity"));
        };
        let Some(left) = as_text_str(self.eval_operand(left, span)?) else {
            return Err(RunnerError::internal(span, "text pair left is not textus"));
        };
        let Some(right) = as_text_str(self.eval_operand(right, span)?) else {
            return Err(RunnerError::internal(span, "text pair right is not textus"));
        };
        Ok(Value::Bool(f(left.as_str(), right.as_str())))
    }

    /// Map with exact integer/bignum callbacks or f64 math; select the declared carrier.
    fn map_numeric(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
        f: impl FnOnce(f64) -> f64,
        exact: impl FnOnce(i128) -> i128,
        unbounded: Option<fn(&handroll::Magnus) -> handroll::Magnus>,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "numeric collection arity"));
        };
        let value = self.eval_operand(receiver, span)?;
        // Keep arbitrary-precision abs/signum exact.
        if let (Value::Magnus(big), Some(unbounded)) = (&value, unbounded) {
            return Ok(crate::inf::from_magnus(unbounded(big)));
        }
        // The exact result may require a different carrier, e.g. abs(i64::MIN).
        if let Some(exact_value) = super::exact_int::int_value(&value) {
            let width = self.resolve_int_width(return_ty);
            return super::exact_int::exact_carrier(exact(exact_value), width)
                .ok_or_else(|| RunnerError::internal(span, NUMERUS_OVERFLOW));
        }
        let numeric = match value {
            Value::Float(v) => f(v),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "numeric receiver type mismatch",
                ));
            }
        };
        // Use the declared carrier so later comparisons do not see an unexpected Float.
        match self.types.get(return_ty.semantic_id()) {
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
                Ok(Value::Int(numeric as i64))
            }
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
                Ok(Value::Float(numeric))
            }
            _ => Err(RunnerError::internal(
                span,
                "numeric collection result type mismatch",
            )),
        }
    }

    /// Route extrema by result shape; scalar Inf avoids f64 promotion.
    fn numeric_extremum(
        &mut self,
        args: &[MirOperand],
        span: Span,
        return_ty: MirType,
        op: fn(&Value, &Value, NumericWidth, Span) -> Result<Value, RunnerError>,
        take_greater: bool,
    ) -> Result<Value, RunnerError> {
        let is_array = matches!(
            self.types.get(return_ty.semantic_id()),
            Type::Array(_) | Type::BoundedArray { .. } | Type::RangedArray { .. }
        );
        let is_tensor = matches!(self.types.get(return_ty.semantic_id()), Type::Tensor(_, _));
        if is_array {
            return self.array_elementwise(args, span, "lista extremum", op, return_ty);
        }
        if is_tensor {
            return self.tensor_elementwise_or_scalar(args, span, "tensor extremum", op, return_ty);
        }
        // Inf extrema must not round arbitrary-precision operands through f64.
        if self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            == Some(NumericWidth::Inf)
        {
            return self.inf_extremum(args, span, take_greater);
        }
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "numeric pair arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        op(&left, &right, NumericWidth::I64, span)
    }

    /// Select an original operand by exact ordering without rounding bignums.
    fn inf_extremum(
        &mut self,
        args: &[MirOperand],
        span: Span,
        take_greater: bool,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "numeric pair arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        let ordering = super::exact_int::cmp_numeric(&left, &right)
            .ok_or_else(|| RunnerError::internal(span, "numeric pair type mismatch"))?;
        Ok(if ordering.is_ge() == take_greater {
            left
        } else {
            right
        })
    }

    /// Sum logical tensor/list cells. Integer partials stay within the shared exact-carrier range;
    /// Inf/Magnus folds use the bignum ceiling. Declared floats select f64 accumulation even when
    /// empty, ensuring float zero instead of integer zero. Word-family policy is applied by stores.
    fn sum_numeric_array(
        &mut self,
        args: &[MirOperand],
        return_ty: MirType,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(span, "collection sum arity"));
        };
        let receiver = self.eval_operand(receiver, span)?;
        let values = match receiver {
            Value::Array(cell) => cell.borrow().clone(),
            Value::Tensor(cell) => self.tensor_logical_values(&cell, span)?,
            _ => return Err(RunnerError::internal(span, "sum receiver type mismatch")),
        };

        // Word-family stores apply wrapping/saturation after exact accumulation.
        if let Some(width) = self.word_family_width_of(return_ty) {
            let overflow = || RunnerError::internal(span, NUMERUS_OVERFLOW);
            let mut total: i128 = 0;
            for value in &values {
                let v = super::exact_int::int_value(value)
                    .ok_or_else(|| RunnerError::internal(span, "word sum element type mismatch"))?;
                total = total.checked_add(v).ok_or_else(overflow)?;
                if !(super::exact_int::EXACT_MIN..=super::exact_int::EXACT_MAX).contains(&total) {
                    return Err(overflow());
                }
            }
            return super::exact_int::exact_carrier(total, width).ok_or_else(overflow);
        }

        // Narrow element bounds do not constrain partial sums; only the completed result reaches a
        // store.
        let width = self
            .prepared
            .width_facts
            .effective(self.types, return_ty.semantic_id())
            .unwrap_or(NumericWidth::I64);
        // Bignum accumulation still enforces the runner resource ceiling.
        if (width == NumericWidth::Inf || values.iter().any(|v| matches!(v, Value::Magnus(_))))
            && !values.iter().any(|v| matches!(v, Value::Float(_)))
        {
            let mut total = handroll::Magnus::zero();
            for value in &values {
                let term = crate::inf::to_magnus(value)
                    .ok_or_else(|| RunnerError::internal(span, "sum element type mismatch"))?;
                total = &total + &term;
                if total.exceeds_ceiling(crate::inf::RUNNER_INF_BIT_CEILING) {
                    return Err(crate::inf::exhausted(span, "summa"));
                }
            }
            return Ok(crate::inf::from_magnus(total));
        }
        // Declared float results need float zero even when no input cell witnesses the carrier.
        let float_result = matches!(
            width,
            NumericWidth::F16 | NumericWidth::BF16 | NumericWidth::F32 | NumericWidth::F64
        );
        if !float_result && !values.iter().any(|v| matches!(v, Value::Float(_))) {
            let overflow = || RunnerError::internal(span, NUMERUS_OVERFLOW);
            let mut total: i128 = 0;
            for value in &values {
                let v = super::exact_int::int_value(value)
                    .ok_or_else(|| RunnerError::internal(span, "sum element type mismatch"))?;
                total = total.checked_add(v).ok_or_else(overflow)?;
                if !(super::exact_int::EXACT_MIN..=super::exact_int::EXACT_MAX).contains(&total) {
                    return Err(overflow());
                }
            }
            let value = super::exact_int::exact_carrier(total, width).ok_or_else(overflow)?;
            if matches!(width, NumericWidth::I64 | NumericWidth::U64) {
                return Ok(value);
            }
            return match value {
                Value::Int(v) => width_checked_add(v, 0, width, span).map(Value::Int),
                Value::UInt(v) => uint_width_checked_add(v, 0, width, span).map(Value::UInt),
                other => Ok(other),
            };
        }
        // F32 inputs widen exactly to f64; the final store handles rounding.
        Ok(Value::Float(sum_float_values(values, span)?))
    }

    /// Return the first winner or `Nil` if empty. Numbers beat NaN; all-NaN keeps index zero.
    fn arg_extremum_index(
        &mut self,
        args: &[MirOperand],
        span: Span,
        want_max: bool,
    ) -> Result<Value, RunnerError> {
        let [receiver] = args else {
            return Err(RunnerError::internal(
                span,
                "collection argmax/argmin arity",
            ));
        };
        let values = match self.eval_operand(receiver, span)? {
            Value::Array(cell) => cell.borrow().clone(),
            _ => {
                return Err(RunnerError::internal(
                    span,
                    "argmax/argmin receiver type mismatch",
                ));
            }
        };
        let mut winner: Option<usize> = None;
        for (index, value) in values.iter().enumerate() {
            match winner {
                None => winner = Some(index),
                Some(best) => {
                    if arg_extremum_replaces(&values[best], value, want_max, span)? {
                        winner = Some(index);
                    }
                }
            }
        }
        Ok(match winner {
            Some(index) => Value::Int(index as i64),
            None => Value::Nil,
        })
    }

    /// Compare absolute or relative/absolute tolerances; default integer pairs use exact fuzzy
    /// equality.
    fn approximate_fractus(
        &mut self,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        match args {
            [receiver, other, tolerance] => {
                let receiver = numeric_as_f64(&self.eval_operand(receiver, span)?, span)?;
                let other = numeric_as_f64(&self.eval_operand(other, span)?, span)?;
                let tolerance = numeric_as_f64(&self.eval_operand(tolerance, span)?, span)?;
                Ok(Value::Bool((receiver - other).abs() <= tolerance))
            }
            [receiver, other, rel_tol, abs_tol, negated] => {
                let negated = matches!(self.eval_operand(negated, span)?, Value::Bool(true));
                // Keep integer pairs exact; decimal/float comparisons take the floating path.
                if let Some(equal) =
                    self.integer_fuzzy_equality(receiver, other, rel_tol, abs_tol, span)?
                {
                    return Ok(Value::Bool(equal != negated));
                }
                let width = self.fuzzy_comparison_width(receiver, other);
                let receiver = self.fuzzy_operand(receiver, span)?;
                let other = self.fuzzy_operand(other, span)?;
                let rel_tol = numeric_as_f64(&self.eval_operand(rel_tol, span)?, span)?;
                let abs_tol = numeric_as_f64(&self.eval_operand(abs_tol, span)?, span)?;
                let receiver = Self::fuzzy_value(receiver, width);
                let other = Self::fuzzy_value(other, width);
                let rel_tol = Self::fuzzy_value(rel_tol, width);
                let abs_tol = Self::fuzzy_value(abs_tol, width);
                let limit = (rel_tol * receiver.abs().max(other.abs())).max(abs_tol);
                let equal = (receiver - other).abs() <= limit;
                Ok(Value::Bool(if negated { !equal } else { equal }))
            }
            _ => Err(RunnerError::internal(span, "approximate comparison arity")),
        }
    }

    /// Use `crate::inf::fuzzy_equal` for integer pairs with tolerances `(1e-9, 0)` and no static
    /// decimal operand. `None` delegates other pairs/tolerances to floating comparison.
    #[expect(
        clippy::float_cmp,
        reason = "exact test for the default tolerance pair, not a closeness check"
    )]
    fn integer_fuzzy_equality(
        &mut self,
        lhs: &MirOperand,
        rhs: &MirOperand,
        rel_tol: &MirOperand,
        abs_tol: &MirOperand,
        span: Span,
    ) -> Result<Option<bool>, RunnerError> {
        let rel = numeric_as_f64(&self.eval_operand(rel_tol, span)?, span)?;
        let abs = numeric_as_f64(&self.eval_operand(abs_tol, span)?, span)?;
        if rel != 1e-9 || abs != 0.0 {
            return Ok(None);
        }
        let left = self.eval_operand(lhs, span)?;
        let right = self.eval_operand(rhs, span)?;
        if self.operand_decimal_width(lhs).is_some() || self.operand_decimal_width(rhs).is_some() {
            return Ok(None);
        }
        Ok(crate::inf::fuzzy_equal(&left, &right))
    }

    /// Unscale declared decimals and convert Inf nearest-even for f64 fuzzy comparison.
    fn fuzzy_operand(&mut self, operand: &MirOperand, span: Span) -> Result<f64, RunnerError> {
        let value = self.eval_operand(operand, span)?;
        if let Some(big) = crate::inf::to_magnus(&value)
            && (matches!(value, Value::Magnus(_)) || self.operand_is_inf(operand))
        {
            return Ok(crate::inf::to_float(&big, NumericWidth::F64));
        }
        if let Value::Int(scaled) = value
            && let Some(scale) = self
                .operand_decimal_width(operand)
                .and_then(crate::decimal_scale_factor)
        {
            return Ok(scaled as f64 / scale as f64);
        }
        numeric_as_f64(&value, span)
    }

    /// Round through f32 unless width is F64, returning an f64 carrier.
    fn fuzzy_value(value: f64, width: NumericWidth) -> f64 {
        if matches!(width, NumericWidth::F64) {
            value
        } else {
            f64::from(value as f32)
        }
    }

    /// Use F64 if either float is F64; F32 for narrower floats; F64 when no float type is known.
    fn fuzzy_comparison_width(&self, lhs: &MirOperand, rhs: &MirOperand) -> NumericWidth {
        let mut saw_f32 = false;
        for operand in [lhs, rhs] {
            let Some(ty) = self.operand_semantic_type(operand) else {
                continue;
            };
            match self.types.get(ty) {
                Type::Primitive(Primitive::Fractus) => return NumericWidth::F64,
                Type::SizedNumeric(Primitive::Fractus, width) | Type::PolicyFloat(_, width) => {
                    if matches!(width, NumericWidth::F64) {
                        return NumericWidth::F64;
                    }
                    saw_f32 = true;
                }
                _ => {}
            }
        }
        if saw_f32 {
            NumericWidth::F32
        } else {
            NumericWidth::F64
        }
    }

    /// Get an active Place base-slot type, ignoring projections; non-places/missing metadata yield
    /// `None`.
    fn operand_semantic_type(&self, operand: &MirOperand) -> Option<TypeId> {
        let MirOperand::Place(place) = operand else {
            return None;
        };
        let frame = self.frames.last()?;
        let slots = &frame.slots;
        let ty = match place.base {
            radix_mir::MirPlaceBase::Local(id) => slots.local_ty(id),
            radix_mir::MirPlaceBase::Temp(id) => slots.temp_ty(id),
        }?;
        Some(ty)
    }

    /// Short-circuit nil before projection/index/call; reject uncaught alternate returns.
    fn eval_option_chain(
        &mut self,
        base: &MirOperand,
        link: &MirOptionChainLink,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let current = self.eval_operand(base, span)?;
        if matches!(current, Value::Nil) {
            return Ok(Value::Nil);
        }
        match link {
            MirOptionChainLink::Field(field) => self.project_field(current, *field, span),
            MirOptionChainLink::VariantField { variant, field } => {
                self.project_variant_field(current, *variant, *field, span)
            }
            MirOptionChainLink::Index(index) => {
                let index = self.eval_operand(index, span)?;
                Self::optional_collection_index(current, &index, span)
            }
            MirOptionChainLink::Call { callee, args } => {
                match self.invoke_call(callee, args, span)? {
                    CallOutcome::Ok(value) => Ok(value),
                    CallOutcome::Err(_) => Err(RunnerError::internal(
                        span,
                        "uncaught alternate return from option chain call",
                    )),
                }
            }
        }
    }

    // PLACE PROJECTION

    /// Read one projection, retaining normal shallow sharing. Checked/proven indices use distinct
    /// helpers; aggregate projections require matching carriers.
    ///
    /// # Errors
    ///
    /// Propagates operand/bounds failures; rejects mismatched carriers or missing fields/metadata.
    /// Only declared-optional struct/variant fields default to `Nil`.
    ///
    /// # Panics
    ///
    /// A proven list index must be in bounds; a false upstream proof panics on direct indexing.
    pub(crate) fn project(
        &mut self,
        value: Value,
        projection: &radix_mir::MirProjection,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match projection {
            radix_mir::MirProjection::Field(field) => self.project_field(value, *field, span),
            radix_mir::MirProjection::VariantField { variant, field } => {
                self.project_variant_field(value, *variant, *field, span)
            }
            radix_mir::MirProjection::Index(index) => {
                let index = self.eval_operand(index, span)?;
                Self::collection_index(value, &index, span)
            }
            radix_mir::MirProjection::ProvenIndex(index) => {
                let index = self.eval_operand(index, span)?;
                Self::collection_index_proven(value, &index, span)
            }
            radix_mir::MirProjection::VectorLane(lane) => match value {
                Value::Vector(lanes) => lanes
                    .borrow()
                    .get(usize::from(*lane))
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, "vector lane out of bounds")),
                _ => Err(RunnerError::internal(span, "vector lane projection base")),
            },
            radix_mir::MirProjection::MatrixCell { row, column } => match value {
                Value::Matrix(matrix) => matrix
                    .borrow()
                    .cell(*row, *column)
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, "matrix cell out of bounds")),
                _ => Err(RunnerError::internal(span, "matrix cell projection base")),
            },
            radix_mir::MirProjection::ClosureCapture {
                environment,
                source,
            } => self.project_closure_capture(value, *environment, *source, span),
            radix_mir::MirProjection::SharedCell => match value {
                Value::SharedCell(cell) => Ok(cell.borrow().clone()),
                _ => Err(RunnerError::internal(
                    span,
                    "shared cell projection base is not a cell",
                )),
            },
        }
    }

    /// Check environment ID, resolve capture source to symbol, then read the field; missing facts
    /// fail.
    fn project_closure_capture(
        &self,
        value: Value,
        environment_id: radix_mir::MirClosureEnvironmentId,
        source: radix_hir::DefId,
        span: Span,
    ) -> Result<Value, RunnerError> {
        let Value::ClosureEnvironment(value_environment, cell) = value else {
            return Err(RunnerError::internal(
                span,
                "closure capture projection base is not an environment",
            ));
        };
        if value_environment != environment_id {
            return Err(RunnerError::internal(
                span,
                "closure capture environment mismatch",
            ));
        }
        let Some(environment) = self.context.closure_environments.get(&environment_id) else {
            return Err(RunnerError::internal(
                span,
                "closure capture metadata is missing",
            ));
        };
        let Some(capture) = environment
            .captures
            .iter()
            .find(|capture| capture.source == source)
        else {
            return Err(RunnerError::internal(
                span,
                "closure capture source is missing",
            ));
        };
        let capture_value = cell
            .borrow()
            .get(&capture.name)
            .cloned()
            .ok_or_else(|| RunnerError::internal(span, "closure capture value is missing"))?;
        Ok(capture_value)
    }

    /// Read aggregate fields; only absent optional struct fields default to `Nil`.
    fn project_field(&self, value: Value, field: Symbol, span: Span) -> Result<Value, RunnerError> {
        match value {
            Value::Struct(def_id, cell) => {
                if let Some(value) = cell.borrow().get(&field).cloned() {
                    return Ok(value);
                }
                if self
                    .context
                    .optional_struct_fields
                    .get(&def_id)
                    .is_some_and(|fields| fields.contains(&field))
                {
                    return Ok(Value::Nil);
                }
                Err(RunnerError::internal(
                    span,
                    format!("missing struct field sym#{}", field.0),
                ))
            }
            Value::Record(cell, _) => cell.borrow().get(&field).cloned().ok_or_else(|| {
                RunnerError::internal(span, format!("missing record field sym#{}", field.0))
            }),
            Value::Tuple(items) => {
                let idx = field.0 as usize;
                items
                    .get(idx)
                    .cloned()
                    .ok_or_else(|| RunnerError::internal(span, "tuple field out of bounds"))
            }
            Value::EnumVariant(_, cell) => cell.borrow().get(&field).cloned().ok_or_else(|| {
                RunnerError::internal(span, format!("missing enum field sym#{}", field.0))
            }),
            _ => Err(RunnerError::internal(
                span,
                "field projection on non-aggregate",
            )),
        }
    }

    /// Clone a requested variant field, retaining sharing. Absent declared-optional fields yield
    /// `Nil`.
    ///
    /// # Errors
    ///
    /// Rejects mismatched variants/carriers or missing non-optional fields.
    pub(crate) fn project_variant_field(
        &self,
        value: Value,
        variant: DefId,
        field: Symbol,
        span: Span,
    ) -> Result<Value, RunnerError> {
        match value {
            Value::EnumVariant(id, cell) if id == variant => {
                if let Some(value) = cell.borrow().get(&field).cloned() {
                    return Ok(value);
                }
                if self
                    .context
                    .optional_struct_fields
                    .get(&variant)
                    .is_some_and(|fields| fields.contains(&field))
                {
                    return Ok(Value::Nil);
                }
                Err(RunnerError::internal(span, "variant field out of bounds"))
            }
            _ => Err(RunnerError::internal(
                span,
                "variant field projection mismatch",
            )),
        }
    }

    // PROVIDERS

    /// Dispatch via Host with stable route identity; kernel Processus argv alone is served locally.
    fn eval_provider(&mut self, provider: &MirProvider, span: Span) -> Result<Value, RunnerError> {
        let identity = provider_identity(provider, self.interner);
        if let MirProviderKind::Kernel(module) = provider.kind {
            // No kernel module serves argv; Host already owns the script arguments.
            if module == radix_mir::KernelModule::Processus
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
            return Err(RunnerError::unsupported(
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

    /// Snapshot sets for fresh algebra results or subset/superset tests; do not mutate inputs.
    fn eval_set_algebra(
        &mut self,
        op: MirCollectionOp,
        args: &[MirOperand],
        span: Span,
    ) -> Result<Value, RunnerError> {
        let [left, right] = args else {
            return Err(RunnerError::internal(span, "set algebra arity"));
        };
        let left = self.eval_operand(left, span)?;
        let right = self.eval_operand(right, span)?;
        let (Value::Set(left_cell), Value::Set(right_cell)) = (left, right) else {
            return Err(RunnerError::internal(
                span,
                "set algebra requires copia operands",
            ));
        };
        let left = left_cell.borrow().clone();
        let right = right_cell.borrow().clone();
        match op {
            MirCollectionOp::Union => {
                let mut out = left.clone();
                out.extend(right.iter().cloned());
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::Intersection => {
                let out = left.intersection(&right).cloned().collect();
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::Difference => {
                let out = left.difference(&right).cloned().collect();
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::SymmetricDifference => {
                let out = left.symmetric_difference(&right).cloned().collect();
                Ok(Value::Set(Rc::new(RefCell::new(out))))
            }
            MirCollectionOp::IsSubset => Ok(Value::Bool(left.is_subset(&right))),
            MirCollectionOp::IsSuperset => Ok(Value::Bool(left.is_superset(&right))),
            _ => Err(RunnerError::unsupported(
                span,
                &format!("set algebra {op:?}"),
            )),
        }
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
/// bounded Numerus targets accept Int and `UInt` fitting i64, with target widths erased. Noninteger
/// values/targets return false; aliases must already be resolved by the caller.
pub(crate) fn integer_tag_matches(value: &Value, target: &Type) -> bool {
    let unbounded = matches!(
        target,
        Type::SizedNumeric(Primitive::Numerus, width) if width.is_unbounded()
    );
    let family = unbounded
        || matches!(
            target,
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _)
        );
    family
        && match value {
            Value::Int(_) => true,
            Value::UInt(magnitude) => unbounded || i64::try_from(*magnitude).is_ok(),
            Value::Magnus(_) => unbounded,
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

/// Construct boxed storage; callers ensure shape/backing length agreement.
fn tensor_value(data: Vec<Value>, shape: Vec<i64>, span: Span) -> Result<Value, RunnerError> {
    tensor_value_kind(data, None, shape, span)
}

/// Construct contiguous storage with a dense hint preserving carriers and finite values; NaN
/// payloads may change. `None` keeps boxed cells. Rejects negative dimensions/stride overflow,
/// not shape/backing mismatch. Nested values remain shared.
/// Build one contiguous tensor value from element values, an optional dense backing
/// kind and a shape, validating exactly as the interpreter's tensor construction does.
///
/// Public for the clif device bridge, which must construct host tensors with the
/// oracle's own stride and dimension checks rather than a parallel implementation.
///
/// # Errors
///
/// Rejects negative dimensions or unrepresentable contiguous strides, exactly as
/// the interpreter's tensor construction does.
pub fn tensor_value_kind(
    data: Vec<Value>,
    kind: Option<DenseKind>,
    shape: Vec<i64>,
    span: Span,
) -> Result<Value, RunnerError> {
    let tensor =
        TensorValue::try_contiguous_typed(DenseStorage::from_values_exact(data, kind), shape)
            .ok_or_else(|| {
                RunnerError::internal(span, "tensor shape has unrepresentable strides")
            })?;
    Ok(Value::Tensor(Rc::new(RefCell::new(tensor))))
}

/// Allocate contiguous backing, using the element's dense kind only when lossless. `None` or a
/// nondense type keeps boxed cells. IDs belong to `types`; callers apply element store policies
/// and ensure shape/backing count agreement. Neither obligation is checked here.
///
/// # Errors
///
/// Rejects negative dimensions or unrepresentable contiguous strides.
pub(crate) fn tensor_value_typed(
    types: &TypeTable,
    data: Vec<Value>,
    element: Option<TypeId>,
    shape: Vec<i64>,
    span: Span,
) -> Result<Value, RunnerError> {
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
            format!("tensor shape element is not numerus: {other:?}"),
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

/// Detect descending same-carrier or Magnus/integer bounds; unhandled pairs return false.
fn interval_bounds_reversed(start: &Value, end: &Value) -> bool {
    match (start, end) {
        (Value::Int(a), Value::Int(b)) => a > b,
        (Value::UInt(a), Value::UInt(b)) => a > b,
        (Value::Float(a), Value::Float(b)) => a > b,
        // Compare large integer bounds without a float round-trip.
        (Value::Magnus(_), Value::Int(_) | Value::UInt(_) | Value::Magnus(_))
        | (Value::Int(_) | Value::UInt(_), Value::Magnus(_)) => {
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
        RunnerError::internal_with_issue(
            span,
            "interval step must be positive",
            "runner_interval_step_not_positive",
        )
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
        RunnerError::internal_with_issue(
            span,
            "range step must be positive",
            "runner_range_step_not_positive",
        )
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
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
                return Ok(Value::Int(0));
            }
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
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

/// Wrap policy errors at span; retain remap/read/transform runner errors.
fn custom_edge_error(error: CustomEdgeValueError<RunnerError>, span: Span) -> RunnerError {
    match error {
        CustomEdgeValueError::Policy(error) => RunnerError::internal(
            span,
            format!("tensor edge policy mapping failed: {error:?}"),
        ),
        CustomEdgeValueError::Remap(error)
        | CustomEdgeValueError::Read(error)
        | CustomEdgeValueError::Transform(error) => error,
    }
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
        | Value::Magnus(_)
        | Value::Float(_)
        | Value::Dec(..)
        | Value::Bool(_)
        | Value::Str(_)
        | Value::Ascii(_)
        | Value::Char(_)
        | Value::Nil
        | Value::Unit
        | Value::Octeti(_)
        | Value::Instans(_)
        | Value::Regex(_)
        | Value::Match(_)
        | Value::Sermo(_)
        | Value::Function(_)
        | Value::Closure(_, _, _)
        | Value::ClosureEnvironment(_, _)
        | Value::GradientHandle(_)
        | Value::Cursor(_)
        | Value::Set(_) => false,
    }
}

/// Evaluate shape expressions against zero-based runtime arguments. Extents are u64; affine steps
/// must remain non-negative, divisions exact and nonzero, and products representable. Bad field
/// paths, argument/axis indices, or carriers return internal errors.
fn shape_expression_value(
    expression: &MirShapeExpr,
    arguments: &[Value],
    span: Span,
) -> Result<u64, RunnerError> {
    match expression {
        MirShapeExpr::Literal(value) => Ok(*value),
        MirShapeExpr::ScalarArgument { argument } => {
            shape_extent(shape_argument(arguments, *argument, span)?, span)
        }
        MirShapeExpr::TensorAxis { argument, axis } => {
            shape_axis(shape_argument(arguments, *argument, span)?, *axis, span)
        }
        MirShapeExpr::TensorFieldAxis {
            argument,
            fields,
            axis,
        } => {
            let mut value = shape_argument(arguments, *argument, span)?.clone();
            for field in fields {
                value = shape_field_value(&value, *field, span)?;
            }
            shape_axis(&value, *axis, span)
        }
        MirShapeExpr::Affine { base, offset } => {
            let base = i128::from(shape_expression_value(base, arguments, span)?);
            let affine = base.checked_add(*offset).ok_or_else(|| {
                RunnerError::internal(span, "tensor shape affine expression overflow")
            })?;
            u64::try_from(affine).map_err(|_| {
                RunnerError::internal(span, "tensor shape affine expression is negative")
            })
        }
        MirShapeExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return Err(RunnerError::internal(
                    span,
                    "tensor shape expression divisor is zero",
                ));
            }
            let numerator = shape_expression_value(numerator, arguments, span)?;
            if numerator % divisor != 0 {
                return Err(RunnerError::internal(
                    span,
                    "tensor shape expression division must be exact",
                ));
            }
            Ok(numerator / divisor)
        }
        MirShapeExpr::Product(factors) => factors.iter().try_fold(1_u64, |product, factor| {
            product
                .checked_mul(shape_expression_value(factor, arguments, span)?)
                .ok_or_else(|| RunnerError::internal(span, "tensor shape product overflow"))
        }),
    }
}

/// Reclassify extent errors with the recoverable shape issue, retaining messages.
/// Evaluate one shape expression against call arguments, mapping evaluation failures
/// to the interpreter's recoverable shape error.
///
/// Public for the clif device bridge, which evaluates serialized shape checks with
/// the oracle's own semantics instead of a parallel implementation.
///
/// # Errors
///
/// Maps an inevaluable expression (bad argument index, negative witness, nonintegral
/// division, overflow) to the interpreter's recoverable shape error.
pub fn recoverable_shape_expression_value(
    expression: &MirShapeExpr,
    arguments: &[Value],
    span: Span,
) -> Result<u64, RunnerError> {
    shape_expression_value(expression, arguments, span).map_err(|error| {
        RunnerError::internal_with_issue(span, error.message, "runner_tensor_shape_invalid_extent")
    })
}

/// Resolve a zero-based argument with conversion/bounds checks.
fn shape_argument(arguments: &[Value], argument: u32, span: Span) -> Result<&Value, RunnerError> {
    let index = usize::try_from(argument)
        .map_err(|_| RunnerError::internal(span, "tensor shape argument index overflow"))?;
    arguments.get(index).ok_or_else(|| {
        RunnerError::internal(span, "tensor shape expression argument is out of range")
    })
}

/// Read tensor extents or Vector axis-zero length; invalid axes/carriers fail.
fn shape_axis(value: &Value, axis: u32, span: Span) -> Result<u64, RunnerError> {
    let axis = usize::try_from(axis)
        .map_err(|_| RunnerError::internal(span, "tensor shape axis index overflow"))?;
    match value {
        Value::Tensor(tensor) => {
            let dimension =
                tensor.borrow().shape.get(axis).copied().ok_or_else(|| {
                    RunnerError::internal(span, "tensor shape axis is out of range")
                })?;
            u64::try_from(dimension)
                .map_err(|_| RunnerError::internal(span, "tensor shape extent is negative"))
        }
        Value::Vector(values) if axis == 0 => u64::try_from(values.borrow().len())
            .map_err(|_| RunnerError::internal(span, "tensor shape extent exceeds u64")),
        Value::Vector(_) => Err(RunnerError::internal(
            span,
            "tensor shape axis is out of range",
        )),
        _ => Err(RunnerError::internal(
            span,
            "tensor shape axis argument is not a tensor or vector",
        )),
    }
}

/// Read non-negative Int/UInt extents as u64.
fn shape_extent(value: &Value, span: Span) -> Result<u64, RunnerError> {
    match value {
        Value::Int(value) => u64::try_from(*value)
            .map_err(|_| RunnerError::internal(span, "tensor shape scalar is negative")),
        Value::UInt(value) => Ok(*value),
        _ => Err(RunnerError::internal(
            span,
            "tensor shape scalar argument is not an integer",
        )),
    }
}

/// Follow fields through shared cells; missing fields/non-record paths fail.
fn shape_field_value(value: &Value, field: Symbol, span: Span) -> Result<Value, RunnerError> {
    let fields = match value {
        Value::Record(fields, _) | Value::Struct(_, fields) | Value::EnumVariant(_, fields) => {
            fields
                .borrow()
                .get(&field)
                .cloned()
                .ok_or_else(|| RunnerError::internal(span, "tensor shape field is missing"))?
        }
        Value::SharedCell(cell) => return shape_field_value(&cell.borrow(), field, span),
        _ => {
            return Err(RunnerError::internal(
                span,
                "tensor shape field path crosses a non-record value",
            ));
        }
    };
    Ok(fields)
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

/// Fold Int/UInt/Float in f64 from zero; other carriers fail, integer precision may be lost.
fn sum_float_values(
    values: impl IntoIterator<Item = Value>,
    span: Span,
) -> Result<f64, RunnerError> {
    values.into_iter().try_fold(0.0, |total, value| {
        let value = match value {
            Value::Int(value) => value as f64,
            Value::UInt(value) => value as f64,
            Value::Float(value) => value,
            _ => return Err(RunnerError::internal(span, "sum element type mismatch")),
        };
        Ok(total + value)
    })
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
        (Value::Int(v), FormatSpec::Layout(layout)) => Ok(render_integer(i128::from(*v), &layout)),
        (Value::UInt(v), FormatSpec::Layout(layout)) => Ok(render_integer(i128::from(*v), &layout)),
        // Render arbitrary-precision integer digits without rounding.
        (Value::Magnus(v), FormatSpec::Layout(layout)) => {
            Ok(radix_types::format_spec::render_magnus(v, &layout))
        }
        (Value::Float(v), FormatSpec::Layout(layout)) => {
            Ok(render_float(*v, &layout, |magnitude| {
                crate::value::display_float_at_width(magnitude, float_width)
            }))
        }
        (Value::Str(v), FormatSpec::Layout(layout)) => Ok(render_text(v, &layout)),
        (Value::Instans(v), FormatSpec::Preset(preset)) => {
            Ok(render_instans_preset(&v.to_rfc3339(), preset))
        }
        _ => Err(RunnerError::internal(
            span,
            "format_value operand not admitted by ¶",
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
        MirLiftOp::Add => "lista add",
        MirLiftOp::Sub => "lista sub",
        MirLiftOp::Mul => "lista mul",
        MirLiftOp::Div => "lista div",
        MirLiftOp::Mod => "lista mod",
        MirLiftOp::TrueDiv => "lista true div",
        MirLiftOp::Lt => "lista lt",
        MirLiftOp::Gt => "lista gt",
        MirLiftOp::LtEq => "lista lt-eq",
        MirLiftOp::GtEq => "lista gt-eq",
        MirLiftOp::Eq => "lista value-eq",
        MirLiftOp::NotEq => "lista value-not-eq",
        MirLiftOp::And => "lista and",
        MirLiftOp::Or => "lista or",
        MirLiftOp::Not => "lista not",
        _ => "lista neg",
    }
}
