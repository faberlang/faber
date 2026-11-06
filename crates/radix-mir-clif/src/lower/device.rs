//! Device and tensor lowering: tensor roots, device calls and fault barriers, tensor
//! collections, and shape bridges and checks.

use super::{
    Block, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirAggregate,
    MirAggregateFields, MirCollectionOp, MirFunction, MirFunctionId, MirOperand, MirParamMode,
    MirPlace, MirRuntimeCall, MirShapeCheck, MirType, Rep, TensorRoots, Type, Value, abi, convert,
    dense_kind_code, rep_of, types,
};

impl FunctionLower<'_, '_> {
    /// Give a function that declares tensor slots a root frame (see [`TensorRoots`]).
    ///
    /// The entry block jumps to a prologue that is filled in last; the first MIR block moves to a
    /// fresh body block so the prologue runs once, before any statement.
    pub(super) fn begin_tensor_roots(&mut self, function: &MirFunction, entry: Block) {
        if self.tensor_slots.is_empty() {
            return;
        }
        let base = self.builder.declare_var(types::I64);
        let prologue = self.builder.create_block();
        let body = self.builder.create_block();
        self.builder.ins().jump(prologue, &[]);
        if let Some(first) = function.blocks.first() {
            debug_assert_eq!(self.blocks.get(&first.id), Some(&entry));
            self.blocks.insert(first.id, body);
        }
        self.roots = Some(TensorRoots {
            base,
            prologue,
            body,
            words: 0,
        });
    }

    /// Emit the prologue: open the frame at its final size and enter the body.
    pub(super) fn finish_tensor_roots(&mut self) -> Lowered<()> {
        let Some(roots) = self.roots.as_ref() else {
            return Ok(());
        };
        let (base, prologue, body, words) = (roots.base, roots.prologue, roots.body, roots.words);
        self.builder.switch_to_block(prologue);
        let count = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(words).unwrap_or(i64::MAX));
        let frame = self
            .call_unrooted(&abi::device::FRAME_ENTER, &[count])?
            .ok_or_else(|| Decline::new("frame address"))?;
        self.builder.def_var(base, frame);
        self.builder.ins().jump(body, &[]);
        Ok(())
    }

    /// Store the handle of every tensor this function holds into its root frame.
    ///
    /// Slots keep one word each for the whole function; the tensor values of the current block
    /// follow them. Emitted before each call that can collect, so a handle the collector must keep
    /// is in the frame whenever it runs.
    pub(super) fn publish_tensors(&mut self) {
        let Some(roots) = self.roots.as_ref() else {
            return;
        };
        let base = self.builder.use_var(roots.base);
        let mut word = 0i32;
        for slot in self.tensor_slots.clone() {
            if let Some(&(variable, Rep::Tensor)) = self.slots.get(&slot) {
                let handle = self.builder.use_var(variable);
                self.builder
                    .ins()
                    .store(MemFlagsData::new(), handle, base, word * 8);
            }
            word += 1;
        }
        for handle in self.block_tensors.clone() {
            self.builder
                .ins()
                .store(MemFlagsData::new(), handle, base, word * 8);
            word += 1;
        }
        if let Some(roots) = self.roots.as_mut() {
            roots.words = roots.words.max(usize::try_from(word).unwrap_or(usize::MAX));
        }
    }

    /// Close this function's root frame; emitted before every return.
    pub(super) fn leave_tensor_roots(&mut self) -> Lowered<()> {
        let Some(roots) = self.roots.as_ref() else {
            return Ok(());
        };
        let base = self.builder.use_var(roots.base);
        self.call_unrooted(&abi::device::FRAME_LEAVE, &[base])?;
        Ok(())
    }

    /// Construct the empty tensor aggregate: the interpreter admits only the
    /// elementless form, so the bridge's empty-tensor symbol is the whole surface.
    pub(super) fn construct_empty_tensor(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        if !matches!(&aggregate.fields, MirAggregateFields::Ordered(items) if items.is_empty()) {
            return Err(Decline::new("tensor construct with elements"));
        }
        let handle = self
            .call_runtime(&abi::device::TENSOR_EMPTY, &[])?
            .expect("tensor empty returns a handle");
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Route one call to a dispatch target through the bridge's device-call symbol.
    ///
    /// Arguments become one tagged cell per declared parameter (integers, floats and
    /// booleans by their scalar carriers, tensors by registry handle); the result list
    /// carries each mutable parameter's final value in declaration order, then the
    /// return value when the callee's result is not unit. Mutable write-back stores
    /// through the caller places, mirroring the interpreter's dispatch contract.
    /// Failable device calls, mutable arguments without caller places, and non-scalar
    /// argument or result carriers decline by name: the bridge marshals exactly these
    /// cells.
    pub(super) fn device_call(
        &mut self,
        destination: Option<&MirPlace>,
        id: MirFunctionId,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let callee = self
            .state
            .input
            .program
            .functions
            .iter()
            .find(|function| function.id == id)
            .ok_or_else(|| Decline::new("unknown callee"))?;
        if callee.error_ty.is_some() {
            return Err(Decline::new("failable device call"));
        }
        // Lane parameters are launch builtins the dispatcher seeds, never call
        // arguments; the interpreter filters them the same way before dispatch.
        let params = callee
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        if args.len() != params.len() {
            return Err(Decline::new("device call arity"));
        }
        let mut cells = Vec::with_capacity(args.len());
        for (param, arg) in params.iter().zip(args) {
            let rep = rep_of(self.state.input.types, param.ty)?;
            if !matches!(rep, Rep::Int | Rep::Float | Rep::Bool | Rep::Tensor) {
                return Err(Decline::new("device call argument representation"));
            }
            if param.mode == MirParamMode::MutRef && !matches!(arg, MirOperand::Place(_)) {
                return Err(Decline::new("device call mutable argument place"));
            }
            cells.push((rep, param.ty, arg));
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .expect("list new returns a handle");
        for &(rep, ty, arg) in &cells {
            let (value, have) = self.scalar(arg)?;
            let value = self.coerce(value, have, rep)?;
            // A float argument carries the value its own store already rounded; the tag
            // alone records the declared width for the bridge's cell decode.
            let tag = self.cell_tag_value(rep, ty)?;
            // The argument list lives for this call only, and its tensors are named by the
            // caller's slots, so the handles are not pinned.
            let bits = self.element_bits_unpinned(value, rep);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        let function = self.builder.ins().iconst(types::I64, i64::from(id.0));
        let mut mutable_mask = 0u64;
        for (index, param) in params.iter().enumerate() {
            if param.mode == MirParamMode::MutRef {
                mutable_mask |= 1 << index;
            }
        }
        let mask_bits = i64::try_from(mutable_mask)
            .map_err(|_| Decline::new("device call mutable mask width"))?;
        let mask = self.builder.ins().iconst(types::I64, mask_bits);
        let results = self
            .call_runtime(&abi::device::DEVICE_CALL, &[function, mask, list])?
            .expect("device call returns a result list");
        // Mutable write-back cells come first, in the same declaration order
        // the mask bits name; only those arguments have a result cell.
        let mut result_index = 0usize;
        for (index, &(rep, _, arg)) in cells.iter().enumerate() {
            if mutable_mask >> index & 1 == 0 {
                continue;
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            result_index += 1;
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let MirOperand::Place(place) = arg else {
                return Err(Decline::new("device call mutable argument place"));
            };
            if place.projections.is_empty() {
                let (variable, _) = self.place_slot(place)?;
                self.builder.def_var(variable, value);
            } else {
                self.write_projected(place, value, rep)?;
            }
        }
        let result_rep = (destination.is_some())
            .then(|| rep_of(self.state.input.types, callee.return_ty))
            .transpose()?
            .filter(|rep| *rep != Rep::Unit);
        if let (Some(destination), Some(rep)) = (destination, result_rep) {
            if !matches!(rep, Rep::Int | Rep::Float | Rep::Bool | Rep::Tensor) {
                return Err(Decline::new("device call result representation"));
            }
            let cell = self.builder.ins().iconst(
                types::I64,
                i64::try_from(result_index)
                    .map_err(|_| Decline::new("device call result width"))?,
            );
            let bits = self
                .call_runtime(&abi::LIST_GET, &[results, cell])?
                .expect("list get returns bits");
            let value = self.element_value(bits, rep);
            let (variable, _) = self.place_slot(destination)?;
            self.builder.def_var(variable, value);
        }
        Ok(())
    }

    /// Lower the bridge-backed tensor collection operations: creation by fill and shape,
    /// checked coordinate reads and coordinate writes. The element carrier comes from the
    /// call's result type (creation) or the receiver's element type (reads/writes); the
    /// shape and index operands are runtime lists of integer cells the bridge validates
    /// with the interpreter's own failure behavior. Optional reads decline by name.
    pub(super) fn tensor_collection(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        match op {
            MirCollectionOp::TensorShape => {
                let ([receiver], Some(destination)) = (args, destination) else {
                    return Err(Decline::new("tensor shape shape"));
                };
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor shape receiver"));
                }
                let extents = self
                    .call_runtime(&abi::device::TENSOR_SHAPE, &[handle])?
                    .expect("tensor shape returns a list");
                self.define_result(destination, Some(extents), Rep::List)
            }
            MirCollectionOp::TensorCreate => {
                let [_, fill, shape] = args else {
                    return Err(Decline::new("tensor create arity"));
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor create without destination"));
                };
                let Type::Tensor(element, _) =
                    self.state.input.types.get(call.return_ty.semantic_id())
                else {
                    return Err(Decline::new("tensor create result type"));
                };
                let kind = dense_kind_code(self.state.input.types, *element)
                    .ok_or_else(|| Decline::new("tensor create element"))?;
                let element_ty = MirType::semantic(*element);
                let (fill, rep) = self.element_operand(fill, element_ty)?;
                let tag = self.cell_tag_value(rep, element_ty)?;
                let bits = self.element_bits(fill, rep);
                let (shape, shape_rep) = self.scalar(shape)?;
                if shape_rep != Rep::List {
                    return Err(Decline::new("tensor create shape operand"));
                }
                let kind = self.builder.ins().iconst(types::I64, kind);
                let handle = self
                    .call_runtime(&abi::device::TENSOR_CREATE, &[tag, bits, shape, kind])?
                    .expect("tensor create returns a handle");
                self.define_result(destination, Some(handle), Rep::Tensor)
            }
            MirCollectionOp::TensorGet => {
                let [receiver, index] = args else {
                    return Err(Decline::new("tensor get arity"));
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor get without destination"));
                };
                if matches!(
                    self.state.input.types.get(call.return_ty.semantic_id()),
                    Type::Option(_)
                ) {
                    return Err(Decline::new("device tensor optional read"));
                }
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor get receiver"));
                }
                let element = self.tensor_element_type(receiver)?;
                let rep = rep_of(self.state.input.types, MirType::semantic(element))?;
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::List {
                    return Err(Decline::new("tensor get index operand"));
                }
                let bits = self
                    .call_runtime(&abi::device::TENSOR_GET, &[handle, index])?
                    .expect("tensor get returns bits");
                let value = self.element_value(bits, rep);
                self.define_result(destination, Some(value), rep)
            }
            MirCollectionOp::TensorSet => {
                let [receiver, index, value] = args else {
                    return Err(Decline::new("tensor set arity"));
                };
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor set receiver"));
                }
                let element = self.tensor_element_type(receiver)?;
                let element_ty = MirType::semantic(element);
                let (value, rep) = self.element_operand(value, element_ty)?;
                let tag = self.cell_tag_value(rep, element_ty)?;
                let bits = self.element_bits(value, rep);
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::List {
                    return Err(Decline::new("tensor set index operand"));
                }
                self.call_runtime(&abi::device::TENSOR_SET, &[handle, index, tag, bits])?;
                Ok(())
            }
            MirCollectionOp::TensorFlatten => {
                let ([receiver], Some(destination)) = (args, destination) else {
                    return Err(Decline::new("tensor flatten shape"));
                };
                let Type::Array(element) = self.state.input.types.get(call.return_ty.semantic_id())
                else {
                    return Err(Decline::new("tensor flatten result type"));
                };
                let element = *element;
                self.tensor_to_list(destination, receiver, element)
            }
            MirCollectionOp::TensorFromFlat => {
                let (flat, shape, fill) = match args {
                    [_, flat, shape] => (flat, shape, None),
                    [_, flat, shape, fill] => (flat, shape, Some(fill)),
                    _ => return Err(Decline::new("tensor from flat arity")),
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor from flat without destination"));
                };
                let Type::Tensor(element, _) =
                    self.state.input.types.get(call.return_ty.semantic_id())
                else {
                    return Err(Decline::new("tensor from flat result type"));
                };
                let element_ty = MirType::semantic(*element);
                let kind = self.flat_kind(*element, "tensor from flat")?;
                let (list, list_rep) = self.scalar(flat)?;
                if list_rep != Rep::List {
                    return Err(Decline::new("tensor from flat source"));
                }
                let extents =
                    self.tensor_extents(call.return_ty, Some(shape), "tensor from flat")?;
                let (fill_tag, fill_bits, flags) = match fill {
                    Some(fill) => {
                        let (value, rep) = self.element_operand(fill, element_ty)?;
                        let tag = self.cell_tag_value(rep, element_ty)?;
                        let bits = self.element_bits_unpinned(value, rep);
                        (tag, bits, 1)
                    }
                    None => (
                        self.builder.ins().iconst(types::I32, 0),
                        self.builder.ins().iconst(types::I64, 0),
                        0,
                    ),
                };
                let kind = self.builder.ins().iconst(types::I64, kind);
                let flags_value = self.builder.ins().iconst(types::I32, flags);
                let handle = self
                    .call_runtime(
                        &abi::device::TENSOR_FROM_FLAT,
                        &[list, extents, kind, fill_tag, fill_bits, flags_value],
                    )?
                    .ok_or_else(|| Decline::new("tensor from flat result"))?;
                // The exact form fails on a count mismatch as any conversion does; the padded
                // form has no recoverable failure.
                let handle = if flags == 0 {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
                    self.finish_conversion(
                        handle,
                        Some((
                            failed,
                            convert::Failure::Call(&abi::device::TENSOR_FLAT_FAILURE),
                        )),
                        None,
                        Rep::Tensor,
                        None,
                    )?
                } else {
                    handle
                };
                self.define_result(destination, Some(handle), Rep::Tensor)
            }
            _ => Err(Decline::new("device collection operation")),
        }
    }

    /// Pass a serialized descriptor and the call's tagged operands to a shape bridge symbol.
    ///
    /// Each operand becomes one tagged cell of a fresh argument list, in order, so a descriptor's
    /// argument indexes name the same operands the interpreter's expression evaluator reads.
    pub(super) fn shape_bridge_call(
        &mut self,
        symbol: &abi::RuntimeSymbol,
        bytes: &[u8],
        args: &[MirOperand],
    ) -> Lowered<Option<Value>> {
        let data = self.state.string_data(bytes)?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let descriptor = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self.builder.ins().iconst(
            types::I64,
            i64::try_from(bytes.len()).map_err(|_| Decline::new("shape descriptor length"))?,
        );
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .expect("list new returns a handle");
        for argument in args {
            let (value, rep) = self.scalar(argument)?;
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        self.call_runtime(symbol, &[descriptor, length, list])
    }

    /// Evaluate one runtime shape extent from the call's operands, as the interpreter's `f64`.
    pub(super) fn tensor_shape_size(
        &mut self,
        destination: Option<&MirPlace>,
        expression: &radix_mir::MirShapeExpr,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Err(Decline::new("shape size without destination"));
        };
        let bytes = crate::abi::encode_shape_size(expression)
            .ok_or_else(|| Decline::new("field-axis shape size"))?;
        let extent = self.shape_bridge_call(&abi::device::TENSOR_SHAPE_SIZE, &bytes, args)?;
        self.define_result(destination, extent, Rep::Float)
    }

    /// Evaluate one serialized shape-check obligation set against the call's operands.
    ///
    /// The bridge decodes the descriptor, evaluates it with the interpreter's expression
    /// evaluator over the marshaled argument cells, and terminates the run on mismatch;
    /// the lowering itself never sees a failure path, exactly like the interpreter's own
    /// fatal shape-mismatch error.
    pub(super) fn tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let bytes = crate::abi::encode_shape_check(check)
            .ok_or_else(|| Decline::new("field-axis shape check"))?;
        self.shape_bridge_call(&abi::device::TENSOR_SHAPE_CHECK, &bytes, args)?;
        Ok(())
    }

    /// Deliver pending device faults before a host effect, as the interpreter's delivery points
    /// do: a program that faulted in a kernel performs no later observable effect. Only a device
    /// route has queued work to deliver.
    pub(super) fn device_barrier(&mut self) -> Lowered<()> {
        if self.state.input.device.is_some() {
            self.call_unrooted(&abi::device::DEVICE_FLUSH, &[])?;
        }
        Ok(())
    }
}
