use super::{
    Block, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirAggregate,
    MirAggregateFields, MirBlockId, MirDeviceBlockOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirPlace, MirStatementKind, ModuleState, Rep, Slot, TensorRoots, TrapCode, Type, TypeId,
    TypeTable, Value, Variable, abi, resolve, types,
};

/// The handled-block routing state of a function that opens an omnia device block.
///
/// Such a function reads the bridge's block-stack depth once at entry (`base`); every block
/// marker and every device call then names that base, so the bridge sees only this function's
/// own blocks. `sites` lists each block this function opens, handler first, so a routed fault
/// can write its text into the error place and jump to that block's `cape` entry.
pub(super) struct DeviceBlocks {
    base: Variable,
    sites: Vec<(MirBlockId, MirPlace)>,
}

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
    ///
    /// A unit slot has no physical value: its declared variable only keeps slot lookup total,
    /// and reads already return none for it. A never-typed destination can still receive a
    /// concrete cell, so defining that variable would give Cranelift a type mismatch.
    pub(super) fn define_slot(&mut self, variable: Variable, value: Value) {
        if self.unit_variables.contains(&variable.as_u32()) {
            return;
        }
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
            return Err(crate::lower::decline_not_yet!(
                "tensor_construct_with_elements",
                "tensor construct with elements"
            ));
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
            return Err(crate::lower::decline_not_yet!(
                "sparse_tensor_construct_with_elements",
                "sparse tensor construct with elements"
            ));
        }
        let Type::Sparsa(element, shape) =
            resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(crate::lower::decline_not_yet!(
                "sparse_tensor_construct_type",
                "sparse tensor construct type"
            ));
        };
        let kind = super::tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!("sparse_tensor_element", "sparse tensor element")
        })?;
        let zero_tag = match resolve(self.state.input.types, *element) {
            Type::Primitive(Primitive::Fractus) | Type::SizedNumeric(Primitive::Fractus, _) => {
                abi::TAG_FLOAT
            }
            Type::Primitive(Primitive::Numerus) | Type::SizedNumeric(Primitive::Numerus, _) => {
                abi::TAG_INT
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "sparse_element_type_is_not_numeric",
                    "sparse element type is not numeric"
                ));
            }
        };
        let dimensions = match self.state.input.types.get_index(*shape) {
            IndexExpr::Tuple(dimensions) => dimensions.clone(),
            IndexExpr::Literal(_) => vec![*shape],
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "sparse_vacua_requires_literal_shape",
                    "sparse vacua requires literal shape"
                ));
            }
        };
        let shape = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("sparse shape list"))?;
        for dimension in dimensions {
            let IndexExpr::Literal(dimension) = self.state.input.types.get_index(dimension) else {
                return Err(crate::lower::decline_not_yet!(
                    "sparse_vacua_requires_literal_shape",
                    "sparse vacua requires literal shape"
                ));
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

    /// Prepare handled-block routing when this function opens an omnia device block on a
    /// device route: read the bridge's block-stack depth as the function's base and collect
    /// every block site. Other functions keep their markers as bookkeeping.
    pub(super) fn begin_device_blocks(&mut self, function: &MirFunction) -> Lowered<()> {
        if self.state.input.device.is_none() {
            return Ok(());
        }
        let mut sites = Vec::new();
        let mut omnia = false;
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter {
                    omnia: opens_omnia,
                    handler,
                }) = &call.intrinsic
                else {
                    continue;
                };
                let Some(radix_mir::MirOperand::Place(error_place)) = call.args.first() else {
                    return Err(Decline::new("device block without an error place"));
                };
                omnia |= opens_omnia;
                sites.push((*handler, error_place.clone()));
            }
        }
        if !omnia {
            return Ok(());
        }
        let depth = self
            .call_unrooted(&abi::device::DEVICE_BLOCK_DEPTH, &[])?
            .ok_or_else(|| Decline::new("device block depth"))?;
        let base = self.builder.declare_var(types::I64);
        self.builder.def_var(base, depth);
        self.device_blocks = Some(DeviceBlocks { base, sites });
        Ok(())
    }

    /// Tag the next device launch with this function's innermost open block.
    pub(super) fn tag_launch_owner(&mut self) -> Lowered<()> {
        if let Some(blocks) = &self.device_blocks {
            let base = self.builder.use_var(blocks.base);
            self.call_unrooted(&abi::device::DEVICE_BLOCK_OWNER, &[base])?;
        }
        Ok(())
    }

    /// Lower one device fault-delivery marker.
    ///
    /// Outside a function that opens an omnia block, a plain block's failable device call waits
    /// at the call and takes its fault there ([`Self::try_device_call`]), so the enter/exit
    /// markers carry no execution state and lower to nothing; a synchronizing delivery point
    /// completes queued work first (the `while` back edge inside a `do device` region), and a
    /// fault recorded there is fatal. In a function that opens an omnia block, every marker
    /// drives the bridge's block stack instead: launches queue under their block, and the
    /// delivery points route a queued fault to its owner's `cape` entry.
    pub(super) fn device_block_marker(&mut self, op: MirDeviceBlockOp) -> Lowered<()> {
        let Some(base) = self.device_blocks.as_ref().map(|blocks| blocks.base) else {
            return match op {
                MirDeviceBlockOp::Enter { omnia: true, .. } => Err(crate::lower::decline_not_yet!(
                    "omnia_device_block",
                    "omnia device block"
                )),
                MirDeviceBlockOp::Enter { omnia: false, .. }
                | MirDeviceBlockOp::Exit { .. }
                | MirDeviceBlockOp::Deliver { sync: false } => Ok(()),
                MirDeviceBlockOp::Deliver { sync: true } => {
                    self.call_runtime(&abi::device::DEVICE_FLUSH, &[])?;
                    Ok(())
                }
            };
        };
        let base = self.builder.use_var(base);
        let routed = match op {
            MirDeviceBlockOp::Enter { omnia, handler } => {
                let omnia = self.builder.ins().iconst(types::I32, i64::from(omnia));
                let handler = self.builder.ins().iconst(types::I64, i64::from(handler.0));
                self.call_unrooted(&abi::device::DEVICE_BLOCK_ENTER, &[omnia, handler])?;
                return Ok(());
            }
            MirDeviceBlockOp::Exit { error_edge } => {
                let flag = self.builder.ins().iconst(types::I32, i64::from(error_edge));
                self.call_unrooted(&abi::device::DEVICE_BLOCK_EXIT, &[base, flag])?
            }
            MirDeviceBlockOp::Deliver { sync } => {
                let flag = self.builder.ins().iconst(types::I32, i64::from(sync));
                self.call_unrooted(&abi::device::DEVICE_BLOCK_DELIVER, &[base, flag])?
            }
        }
        .ok_or_else(|| Decline::new("device block routing result"))?;
        self.route_device_fault(routed)
    }

    /// Continue when `routed` is zero; otherwise store the routed fault text into the chosen
    /// block's error place and jump to that block's `cape` entry.
    fn route_device_fault(&mut self, routed: Value) -> Lowered<()> {
        let sites = self
            .device_blocks
            .as_ref()
            .map(|blocks| blocks.sites.clone())
            .ok_or_else(|| Decline::new("device block routing state"))?;
        let route = self.builder.create_block();
        let resume = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let none = self.builder.ins().icmp(IntCC::Equal, routed, zero);
        self.builder.ins().brif(none, resume, &[], route, &[]);
        self.builder.switch_to_block(route);
        let bits = self
            .call_unrooted(&abi::device::DEVICE_BLOCK_ERROR, &[])?
            .ok_or_else(|| Decline::new("device block error text"))?;
        for (handler, error_place) in sites {
            let hit = self.builder.create_block();
            let next = self.builder.create_block();
            let wanted = self
                .builder
                .ins()
                .iconst(types::I64, i64::from(handler.0) + 1);
            let is_site = self.builder.ins().icmp(IntCC::Equal, routed, wanted);
            self.builder.ins().brif(is_site, hit, &[], next, &[]);
            self.builder.switch_to_block(hit);
            let error = self.element_value(bits, Rep::Text);
            let (variable, slot_rep) = self.place_slot(&error_place)?;
            let error = self.coerce(error, Rep::Text, slot_rep)?;
            self.define_slot(variable, error);
            let target = self.block(handler)?;
            self.builder.ins().jump(target, &[]);
            self.builder.switch_to_block(next);
        }
        self.builder.ins().trap(TrapCode::unwrap_user(1));
        self.builder.switch_to_block(resume);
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
