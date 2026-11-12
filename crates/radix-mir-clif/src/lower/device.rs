use super::{
    Block, Decline, FunctionLower, InstBuilder, Lowered, MemFlagsData, MirAggregate,
    MirAggregateFields, MirFunction, MirFunctionId, MirPlace, ModuleState, Rep, Slot, TensorRoots,
    Type, TypeId, TypeTable, Value, Variable, abi, resolve, types,
};

impl ModuleState<'_> {
    /// Whether `function` is a device dispatch target: never emitted, always routed
    /// through the bridge's device-call symbol. No device route means no targets.
    pub(super) fn device_target(&self, function: MirFunctionId) -> bool {
        self.input
            .device
            .is_some_and(|device| device.dispatch_targets.contains(&function))
    }
}

/// Identify tuple payloads whose list-tagged cells can reach tensor handles. Device results
/// contain tensors and nested tuples; authored lists and closures can retain those tuples too.
/// Scalar tuples and integer intervals share the representation but need no publication.
pub(super) fn tuple_tensor_payload(table: &TypeTable, ty: TypeId) -> bool {
    match resolve(table, ty) {
        Type::Tuple(parts) => parts.iter().any(|part| tuple_tensor_payload(table, *part)),
        Type::Array(inner)
        | Type::BoundedArray { element: inner, .. }
        | Type::Vector(inner, _)
        | Type::Cursor(inner)
        | Type::Ref(_, inner)
        | Type::Promissum(inner) => tuple_tensor_payload(table, *inner),
        // A closure's signature does not describe the cells in its captured environment.
        Type::Tensor(..) | Type::Sparsa(..) | Type::Func(_) => true,
        _ => false,
    }
}

impl FunctionLower<'_, '_> {
    /// Give a function that declares tensor slots or tensor-bearing tuple slots a root frame
    /// (see [`TensorRoots`]).
    ///
    /// The entry block jumps to a prologue that is filled in last; the first MIR block moves to a
    /// fresh body block so the prologue runs once, before any statement.
    pub(super) fn begin_tensor_roots(&mut self, function: &MirFunction, entry: Block) {
        if self.tensor_slots.is_empty()
            && (self.state.input.device.is_none() || self.tuple_slots.is_empty())
        {
            return;
        }
        let base = self.builder.declare_var(types::I64);
        let tuples = self.builder.declare_var(types::I64);
        let tuple_params = function
            .params
            .iter()
            .filter_map(|param| {
                let &(variable, _) = self.slots.get(&Slot::Local(param.local))?;
                let word = self.tuple_slots.iter().position(|root| *root == variable)?;
                Some((word, self.builder.use_var(variable)))
            })
            .collect();
        let prologue = self.builder.create_block();
        let body = self.builder.create_block();
        self.builder.ins().jump(prologue, &[]);
        if let Some(first) = function.blocks.first() {
            debug_assert_eq!(self.blocks.get(&first.id), Some(&entry));
            self.blocks.insert(first.id, body);
        }
        self.roots = Some(TensorRoots {
            base,
            tuples,
            tuple_params,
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
        let (base, tuples, prologue, body, words) = (
            roots.base,
            roots.tuples,
            roots.prologue,
            roots.body,
            roots.words,
        );
        let tuple_params = roots.tuple_params.clone();
        self.builder.switch_to_block(prologue);
        let count = self.builder.ins().iconst(
            types::I64,
            i64::try_from(words + self.tuple_slots.len()).unwrap_or(i64::MAX),
        );
        let frame = self
            .call_unrooted(&abi::device::FRAME_ENTER, &[count])?
            .ok_or_else(|| Decline::new("frame address"))?;
        self.builder.def_var(base, frame);
        let tuple_base = self
            .builder
            .ins()
            .iadd_imm_s(frame, i64::try_from(words * 8).unwrap_or(i64::MAX));
        self.builder.def_var(tuples, tuple_base);
        for (word, value) in tuple_params {
            self.store_tuple_root(tuple_base, word, value);
        }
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

    /// Define a whole slot and update its aggregate root on assignment.
    /// Tensor slots retain their existing collecting-call publication policy.
    pub(super) fn define_slot(&mut self, variable: Variable, value: Value) {
        self.builder.def_var(variable, value);
        if let Some(roots) = &self.roots
            && let Some(word) = self.tuple_slots.iter().position(|root| *root == variable)
        {
            let base = self.builder.use_var(roots.tuples);
            self.store_tuple_root(base, word, value);
        }
    }

    /// Tag and publish one arena list pointer in the tuple region of the frame.
    fn store_tuple_root(&mut self, base: Value, word: usize, value: Value) {
        let tag = self
            .builder
            .ins()
            .iconst(types::I64, abi::device::AGGREGATE_ROOT_TAG);
        let tagged = self.builder.ins().bor(value, tag);
        self.builder.ins().store(
            MemFlagsData::new(),
            tagged,
            base,
            i32::try_from(word * 8).expect("tuple root offset"),
        );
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

    /// Sparse vacua retains its literal declared shape and zero-filled numeric storage.
    /// The runner uses the same tensor cell, so ordinary tensor roots and accessors apply.
    pub(super) fn construct_sparse_tensor(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        use radix_types::{IndexExpr, Primitive};

        if !matches!(&aggregate.fields, MirAggregateFields::Ordered(items) if items.is_empty()) {
            return Err(Decline::new("sparse tensor construct with elements"));
        }
        let Type::Sparsa(element, shape) =
            resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(Decline::new("sparse tensor construct type"));
        };
        let kind = super::tensor_kind_code(self.state.input.types, *element)
            .ok_or_else(|| Decline::new("sparse tensor element"))?;
        let zero_tag = match resolve(self.state.input.types, *element) {
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
                abi::TAG_FLOAT
            }
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
                abi::TAG_INT
            }
            _ => return Err(Decline::new("sparse element type is not numeric")),
        };
        let dimensions = match self.state.input.types.get_index(*shape) {
            IndexExpr::Tuple(dimensions) => dimensions.clone(),
            IndexExpr::Literal(_) => vec![*shape],
            _ => return Err(Decline::new("sparse vacua requires literal shape")),
        };
        let shape = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("sparse shape list"))?;
        for dimension in dimensions {
            let IndexExpr::Literal(dimension) = self.state.input.types.get_index(dimension) else {
                return Err(Decline::new("sparse vacua requires literal shape"));
            };
            let dimension = i64::try_from(*dimension)
                .map_err(|_| Decline::new("sparse shape dimension overflow"))?;
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
            let extent = self.builder.ins().iconst(types::I64, dimension);
            self.call_runtime(&abi::LIST_PUSH, &[shape, tag, extent])?;
        }
        let tag = self.builder.ins().iconst(types::I32, zero_tag);
        let zero = self.builder.ins().iconst(types::I64, 0);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(&abi::device::TENSOR_CREATE, &[tag, zero, shape, kind])?
            .ok_or_else(|| Decline::new("sparse tensor result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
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
