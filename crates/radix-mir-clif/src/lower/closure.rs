//! Function-value ABI adapters, capture records, and shared binding cells.
//!
//! Reads MIR closure values and constructions together with `StructMeta::environments`, the
//! matching type table, and interner. Capture analysis and MIR construction belong to
//! `radix-mir-lower`; slot declaration, projection access, and direct/failable calls live in
//! `lower.rs`. The public `emit_object`/`emit_jit` boundary supplies validated,
//! capability-qualified MIR; these routines rely on that preparation rather than repeating it.
//!
//! A function value is a runtime list `[code, environment]`. An ordinary indirect call passes
//! `(arena, environment, user arguments...)`: a plain function uses a cached shim that discards
//! the environment, whereas a closure body receives its capture record after the arena.
//! Capture positions follow the environment metadata, not the supplied named-field order.
//! Shared captures retain a one-element list cell, so rebinding remains visible to every
//! closure holding that cell. Whole slots containing cells or environments need their physical
//! representation established before the function's variables are declared. The construction scan
//! supplies those overrides; it does not infer cell aliases or enforce an allocation lifetime.
//!
//! These routines emit CLIF, runtime calls, and lazily queued shim definitions; they do not
//! allocate runtime objects or execute MIR in the compiler. `FunctionLower` setup must install
//! the arena before emitting runtime calls, whose helper panics without it. Missing metadata,
//! unsupported representations, and Cranelift errors return `Decline` without diagnostic output;
//! partial emission is not rolled back. No files are written or processes launched here.
//! Input identities and function-object layout must be coherent: indirect calls do not validate
//! the object's tags or the code pointer's signature. Final object/JIT assembly lives in `jit.rs`.

use radix_mir::{MirClosureValue, MirOperand};

use super::{
    AbiParam, Decline, FuncId, FunctionBuilder, FunctionBuilderContext, FunctionLower, InstBuilder,
    Lowered, MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCaptureMode,
    MirClosureEnvironment, MirClosureEnvironmentId, MirFunction, MirFunctionId, MirPlace,
    MirPlaceBase, MirStatement, MirStatementKind, MirType, Module, ModuleState, Rep, Slot, Type,
    Value, abi, cranelift_error, rep_of, resolve, types,
};

/// Find a body's capture metadata by program-local function ID, returning an owned copy.
///
/// `None` means no environment describes this function. Producers must supply at most one:
/// duplicate descriptions are not diagnosed here, and the first map value found wins.
fn environment_of(
    state: &ModuleState<'_>,
    function: MirFunctionId,
) -> Option<MirClosureEnvironment> {
    state
        .input
        .structs
        .environments
        .values()
        .find(|environment| environment.function == function)
        .cloned()
}

impl ModuleState<'_> {
    /// Return the capture metadata that adds a hidden environment parameter to `function`.
    ///
    /// `None` means no hidden capture-record parameter is needed. The returned clone may be used
    /// while mutating module state; its IDs and symbols still belong to the input program's tables.
    pub(super) fn closure_environment(
        &self,
        function: MirFunctionId,
    ) -> Option<MirClosureEnvironment> {
        environment_of(self, function)
    }

    /// Declare or reuse the adapter for a plain function referenced as a value.
    ///
    /// Inserts an ignored `i64` environment after the arena parameter, preserving the target's
    /// other parameters and returns. A new declaration is cached by MIR function ID and queued
    /// for `define_value_shim`; this does not define the body. The caller must select a plain
    /// function, not a body already requiring an environment. All existing parameters, including
    /// any generator collector, are preserved after the inserted environment; ordinary indirect
    /// calls here do not supply such a collector.
    ///
    /// # Errors
    ///
    /// Returns `Decline` for an unknown function, unsupported signature, or declaration failure.
    pub(super) fn value_shim(&mut self, function: MirFunctionId) -> Lowered<FuncId> {
        if let Some(found) = self.shims.get(&function) {
            return Ok(*found);
        }
        // A function value is called through paths that read its result as a signed `i64`.
        if self.patterns.returns(function) {
            return Err(crate::lower::decline_not_yet!(
                "function_value_of_a_u64_pattern",
                "function value of a u64 pattern"
            ));
        }
        // The optional-parameter boxes are inferred from direct calls only; a call through a
        // function value could pass none to a parameter that inference left plain.
        if self
            .input
            .structs
            .optional_params
            .keys()
            .any(|(callee, _)| *callee == function)
        {
            return Err(crate::lower::decline_not_yet!(
                "function_value_with_an_optional_parameter",
                "function value with an optional parameter",
            ));
        }
        let target = self
            .input
            .program
            .functions
            .iter()
            .find(|candidate| candidate.id == function)
            .ok_or_else(|| Decline::new("unknown function value"))?;
        let mut signature = self.signature_for(target)?;
        signature.params.insert(1, AbiParam::new(types::I64));
        let id = self
            .module
            .declare_anonymous_function(&signature)
            .map_err(cranelift_error)?;
        self.shims.insert(function, id);
        self.pending_shims.push(function);
        Ok(id)
    }
}

/// Define the queued function-value adapter, forwarding the arena, arguments, and all returns.
///
/// `function` must be a plain MIR function in this module. Declaring the underlying target can
/// queue its body for the outer lowering loop. The environment is deliberately ignored, so the
/// zero environment used by `plain_function_value` is never dereferenced. The module's pending
/// work loop defines this shim once, then drains any target bodies discovered by its declaration.
///
/// # Errors
///
/// Unknown IDs, unsupported signatures, and Cranelift declaration/definition failures decline.
pub(super) fn define_value_shim(
    state: &mut ModuleState<'_>,
    function: MirFunctionId,
) -> Lowered<()> {
    let shim = state.value_shim(function)?;
    let target = state.function_id(function)?;
    let mut signature = state.module.make_signature();
    let callee = state
        .input
        .program
        .functions
        .iter()
        .find(|candidate| candidate.id == function)
        .ok_or_else(|| Decline::new("unknown function value"))?;
    let inner = state.signature_for(callee)?;
    signature.params.push(AbiParam::new(state.pointer));
    signature.params.push(AbiParam::new(types::I64));
    signature
        .params
        .extend(inner.params.iter().skip(1).copied());
    signature.returns.extend(inner.returns.iter().copied());
    let mut context = state.module.make_context();
    context.func.signature = signature;
    let mut builder_context = FunctionBuilderContext::new();
    {
        let mut builder = FunctionBuilder::new(&mut context.func, &mut builder_context);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        let params = builder.block_params(block).to_vec();
        let reference = state.module.declare_func_in_func(target, builder.func);
        // The arena belongs to every generated call; only the function-value environment is extra.
        let mut call_args = vec![params[0]];
        call_args.extend_from_slice(&params[2..]);
        let call = builder.ins().call(reference, &call_args);
        let results = builder.inst_results(call).to_vec();
        builder.ins().return_(&results);
        builder.seal_all_blocks();
        builder.finalize(state.module.isa().frontend_config());
    }
    state
        .module
        .define_function(shim, &mut context)
        .map_err(|error| Decline::new(format!("cranelift: {error:?}")))
}

impl FunctionLower<'_, '_> {
    /// Emit allocation of a function-value list with code at index zero and environment at one.
    ///
    /// `code` must be callable with the function-value ABI and `environment` must be its matching
    /// record handle, or zero for a plain-function shim. List payloads are `i64` carriers; the
    /// integer/record tags describe storage, not a dynamic signature check. The returned value is
    /// the emitted list handle, not an allocation in the compiler process.
    ///
    /// # Errors
    ///
    /// Runtime import or result-shape failures decline; allocation happens in generated code.
    pub(super) fn function_object(&mut self, code: Value, environment: Value) -> Lowered<Value> {
        let object = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, abi::TAG_FUNCTION_CODE);
        self.call_runtime(&abi::LIST_PUSH, &[object, tag, code])?;
        let tag = self.builder.ins().iconst(types::I32, abi::TAG_STRUCT);
        self.call_runtime(&abi::LIST_PUSH, &[object, tag, environment])?;
        Ok(object)
    }

    /// Emit a plain function value using its cached adapter and a zero, unused environment.
    ///
    /// The function must exist in the input and use the plain-function ABI. The zero environment
    /// is an unused sentinel for the shim, not an empty capture record that may be read.
    ///
    /// # Errors
    ///
    /// Adapter declaration, address materialization, and runtime-list emission may return
    /// `Decline`.
    pub(super) fn plain_function_value(&mut self, function: MirFunctionId) -> Lowered<Value> {
        let shim = self.state.value_shim(function)?;
        let reference = self
            .state
            .module
            .declare_func_in_func(shim, self.builder.func);
        let pointer = self.state.pointer;
        let code = self.builder.ins().func_addr(pointer, reference);
        let none = self.builder.ins().iconst(types::I64, 0);
        self.function_object(code, none)
    }

    /// Emit a closure object pairing the body address with its already-built environment record.
    ///
    /// The input's environment metadata must identify the body so its declared signature includes
    /// the hidden parameter. The record's capture layout and its correspondence to this body are
    /// trusted rather than checked again here; this does not copy or rebuild captures.
    ///
    /// # Errors
    ///
    /// A non-record environment or unavailable callee/runtime import returns `Decline`.
    pub(super) fn closure_value(&mut self, closure: &MirClosureValue) -> Lowered<Value> {
        let (environment, rep) = self.scalar(&closure.environment)?;
        if rep != Rep::Record {
            return Err(Decline::new("closure environment representation"));
        }
        let reference = self.function_ref(closure.function)?;
        let pointer = self.state.pointer;
        let code = self.builder.ins().func_addr(pointer, reference);
        self.function_object(code, environment)
    }

    /// Emit reads of `(code, environment)` from a well-formed function-value list.
    ///
    /// The caller must supply the layout created by `function_object`. No tag or signature check
    /// is emitted; list access uses the runtime's bounds checks. Reading an arbitrary list as a
    /// function object is not made safe by these accesses succeeding.
    ///
    /// # Errors
    ///
    /// Runtime import/result failures return `Decline`; invalid object contents are not diagnosed.
    pub(super) fn function_parts(&mut self, object: Value) -> Lowered<(Value, Value)> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let one = self.builder.ins().iconst(types::I64, 1);
        let code = self
            .call_runtime(&abi::LIST_GET, &[object, zero])?
            .ok_or_else(|| Decline::new("function code"))?;
        let environment = self
            .call_runtime(&abi::LIST_GET, &[object, one])?
            .ok_or_else(|| Decline::new("function environment"))?;
        Ok((code, environment))
    }

    /// Emit an indirect ordinary call through a function object described by `ty`.
    ///
    /// `ty` must resolve to a function type matching the object's code, and `args` must have the
    /// validated arity and parameter types. The emitted ABI prefixes the arena and environment;
    /// mutable-reference arguments use scratch addresses and are read back after the call.
    /// `None` means the ABI has no result (unit), not a failed call. The caller must route failable
    /// and generator calls elsewhere: this path does not inspect the function type's error channel
    /// or construct a generator collector. `try_indirect_target` in `lower.rs` handles alternate
    /// exits.
    ///
    /// # Errors
    ///
    /// Non-function types, unsupported representations, and argument/runtime lowering failures
    /// decline. Arity and code-pointer signature compatibility are not checked.
    ///
    /// # Panics
    ///
    /// Panics if function setup has not installed the arena parameter.
    pub(super) fn indirect_call_value(
        &mut self,
        object: Value,
        ty: MirType,
        args: &[MirOperand],
    ) -> Lowered<Option<(Value, Option<Value>, Rep)>> {
        let (pointer, environment) = self.function_parts(object)?;
        let table = self.state.input.types;
        let Type::Func(signature) = resolve(table, ty.semantic_id()) else {
            return Err(Decline::new("call of a non-function"));
        };
        let flags = self.type_address_flags(signature);
        let mut abi_signature = self.state.module.make_signature();
        abi_signature.params.push(AbiParam::new(self.state.pointer));
        abi_signature.params.push(AbiParam::new(types::I64));
        let mut wanted = Vec::with_capacity(signature.params.len());
        for (position, param) in signature.params.iter().enumerate() {
            let rep = super::function_param_rep(table, param)?;
            // A unit parameter is erased from the ABI and its argument is omitted; the
            // full-length `wanted` list keeps positions aligned with `args`.
            if let Some(cl) = rep.cl_type() {
                let cl = if flags.get(position).copied().unwrap_or(false) {
                    types::I64
                } else {
                    cl
                };
                abi_signature.params.push(AbiParam::new(cl));
                if rep == Rep::ByteRef {
                    abi_signature.params.push(AbiParam::new(types::I64));
                }
            }
            wanted.push(rep);
        }
        let result_rep = rep_of(table, MirType::semantic(signature.ret))?;
        let wide_sret_bits = super::wide_limbs::wide_rep_bits(result_rep);
        if wide_sret_bits.is_some() {
            abi_signature.params.push(AbiParam::new(self.state.pointer));
        } else if let Some(cl) = result_rep.cl_type() {
            abi_signature.returns.push(AbiParam::new(cl));
            if result_rep == Rep::ByteRef {
                abi_signature.returns.push(AbiParam::new(types::I64));
            }
        }
        let mut values = Vec::with_capacity(args.len() + 3);
        values.push(self.abi.arena());
        values.push(environment);
        let returns = self.call_arguments(&flags, args, &wanted, None, &mut values)?;
        let wide_sret = wide_sret_bits.map(|bits| {
            let sret = self.alloc_wide_stack_slot(bits);
            values.push(sret);
            sret
        });
        let signature_ref = self.builder.import_signature(abi_signature);
        self.publish_tensors();
        let call = self
            .builder
            .ins()
            .call_indirect(signature_ref, pointer, &values);
        self.read_back_arguments(args, &returns)?;
        let results = self.builder.inst_results(call).to_vec();
        Ok(wide_sret
            .or_else(|| results.first().copied())
            .map(|result| {
                (
                    result,
                    if result_rep == Rep::ByteRef {
                        results.get(1).copied()
                    } else {
                        None
                    },
                    result_rep,
                )
            }))
    }

    /// Adapt a call destination with projections by receiving into a fresh temporary first.
    ///
    /// Ordinary call lowering writes whole variables, so shared-cell, field, or element results
    /// must pass through `write_projected` after the call, not bypass the projection's store rules.
    /// Only call/runtime-call statements are accepted. `destination` must be that statement's
    /// projected destination with a supported value type. The scratch slot is added to this
    /// function's physical-slot and semantic-type tables, then used to re-enter statement lowering
    /// without recursively taking the projected-destination path.
    ///
    /// # Errors
    ///
    /// Unsupported statements, result types, and call/store failures return `Decline` after any
    /// partial emission; the scratch declaration is not removed on failure.
    pub(super) fn statement_into_projection(
        &mut self,
        statement: &MirStatement,
        destination: &MirPlace,
    ) -> Lowered<()> {
        let ty = self.place_type(destination)?;
        let rep = rep_of(self.state.input.types, ty)?;
        // Stay above declared and previously synthesized temporaries, including unused MIR slots.
        let scratch = self.slots.allocate_scratch_temp();
        let slot = Slot::Temp(scratch);
        self.declare(slot, rep, ty);
        let target = MirPlace {
            base: MirPlaceBase::Temp(scratch),
            projections: Vec::new(),
        };
        let kind = match &statement.kind {
            MirStatementKind::Call { callee, args, .. } => MirStatementKind::Call {
                destination: Some(target.clone()),
                callee: callee.clone(),
                args: args.clone(),
            },
            MirStatementKind::RuntimeCall { call, .. } => MirStatementKind::RuntimeCall {
                destination: Some(target.clone()),
                call: call.clone(),
            },
            _ => return Err(Decline::new("projected destination")),
        };
        self.statement(&MirStatement {
            kind,
            span: statement.span,
        })?;
        let (variable, _) = self.slot(slot)?;
        let value = self.builder.use_var(variable);
        self.write_projected(destination, value, rep)
    }

    /// Emit a capture record using metadata order and named operands from `aggregate`.
    ///
    /// Every declared capture must have a supplied operand with the same interned name. Shared
    /// captures must already be list cells and retain their identity; other captures use the
    /// declared capture type's element conversion. Extra supplied names are not consumed, and a
    /// repeated name uses its first operand. Initializer evaluation must already be sequenced in
    /// MIR; the metadata order here controls record layout, not source expression evaluation.
    /// The destination must be a whole slot predeclared as `Rep::Record`.
    ///
    /// # Errors
    ///
    /// Unknown environments, missing captures, non-named fields, invalid representations, and
    /// runtime emission failures return `Decline`. Record allocation occurs when the code runs.
    pub(super) fn construct_environment(
        &mut self,
        destination: &MirPlace,
        id: MirClosureEnvironmentId,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let environment = self
            .state
            .input
            .structs
            .environments
            .get(&id)
            .cloned()
            .ok_or_else(|| Decline::new("unknown closure environment"))?;
        let MirAggregateFields::Named(supplied) = &aggregate.fields else {
            return Err(Decline::new("closure environment fields"));
        };
        let name = self.text_literal(b"closure")?;
        let variant = self.builder.ins().iconst(types::I32, 0);
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant])?
            .ok_or_else(|| Decline::new("record new result"))?;
        // Projection reads use these metadata positions, regardless of initializer field order.
        for (position, capture) in environment.captures.iter().enumerate() {
            let Some(item) = supplied.iter().find(|item| item.name == capture.name) else {
                return Err(Decline::new("closure capture without a value"));
            };
            let (value, rep) = if capture.mode == MirCaptureMode::Shared {
                let (value, rep) = self.scalar(&item.value)?;
                if rep != Rep::List {
                    return Err(Decline::new("shared capture without a cell"));
                }
                (value, rep)
            } else {
                self.element_operand(&item.value, capture.ty)?
            };
            let text = self.state.input.interner.resolve(capture.name).to_owned();
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            self.set_record_field(record, position, &text, tag, value, rep, false)?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("closure environment destination"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Emit a one-element shared cell whose payload uses `aggregate.ty` as its content type.
    ///
    /// Requires exactly one ordered operand and a whole destination slot predeclared as a list.
    /// The semantic content type is not the cell's physical representation. Later cell projection
    /// reads and writes in `lower.rs` address element zero, preserving this list's identity.
    ///
    /// # Errors
    ///
    /// Invalid fields, unsupported element/destination representations, or runtime emission
    /// failures return `Decline`.
    pub(super) fn construct_cell(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("shared cell fields"));
        };
        let [MirAggregateItem::Operand(operand)] = items.as_slice() else {
            return Err(Decline::new("shared cell fields"));
        };
        let (value, rep) = self.element_operand(operand, aggregate.ty)?;
        let cell = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(rep)?);
        self.push_list_element(cell, tag, value, rep)?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::List {
            return Err(Decline::new("shared cell destination"));
        }
        self.builder.def_var(variable, cell);
        Ok(())
    }

    /// Resolve a captured definition to its zero-based position, semantic type, and capture mode.
    ///
    /// Both IDs belong to the input's closure metadata. A shared capture's returned type describes
    /// its content, while its stored value is a cell handle. The position is the record layout
    /// index used by `construct_environment`; it is not the capture's source-definition ID.
    ///
    /// # Errors
    ///
    /// Unknown environments or sources return `Decline`; duplicate sources select the first entry.
    pub(super) fn capture_slot(
        &self,
        id: MirClosureEnvironmentId,
        source: radix_hir::DefId,
    ) -> Lowered<(usize, MirType, MirCaptureMode)> {
        let environment = self
            .state
            .input
            .structs
            .environments
            .get(&id)
            .ok_or_else(|| Decline::new("unknown closure environment"))?;
        environment
            .captures
            .iter()
            .position(|capture| capture.source == source)
            .map(|position| {
                let capture = &environment.captures[position];
                (position, capture.ty, capture.mode)
            })
            .ok_or_else(|| Decline::new("unknown closure capture"))
    }

    /// The interned spelling of the capture at `position`, the field name its
    /// environment record was built with (see `construct_environment`).
    pub(super) fn capture_name(
        &self,
        id: MirClosureEnvironmentId,
        position: usize,
    ) -> Lowered<String> {
        let capture = self
            .state
            .input
            .structs
            .environments
            .get(&id)
            .and_then(|environment| environment.captures.get(position))
            .ok_or_else(|| Decline::new("unknown closure capture"))?;
        Ok(self.state.input.interner.resolve(capture.name).to_owned())
    }
}

/// Collect whole destination slots constructed as `(shared cells, closure environments)`.
///
/// The sets override semantic slot types during variable declaration: cells are lists and
/// environments are records even when their MIR types describe the content. Projected
/// destinations and other statements are ignored; this is a construction scan, not alias or
/// dataflow analysis. Empty sets mean no matching whole-slot constructions were found. The scan
/// includes unreachable blocks so every syntactically constructed slot has a consistent CLIF type.
/// It does not reject a slot appearing in both sets; `declare_function_slots` gives cells
/// precedence.
pub(super) fn construction_slots(
    function: &MirFunction,
) -> (handroll::FxHashSet<Slot>, handroll::FxHashSet<Slot>) {
    let mut cells = handroll::FxHashSet::default();
    let mut environments = handroll::FxHashSet::default();
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::Construct {
                destination,
                aggregate,
            } = &statement.kind
            else {
                continue;
            };
            if !destination.projections.is_empty() {
                continue;
            }
            let slot = match destination.base {
                MirPlaceBase::Local(id) => Slot::Local(id),
                MirPlaceBase::Temp(id) => Slot::Temp(id),
            };
            match aggregate.kind {
                MirAggregateKind::SharedCell => {
                    cells.insert(slot);
                }
                MirAggregateKind::ClosureEnvironment(_) => {
                    environments.insert(slot);
                }
                _ => {}
            }
        }
    }
    (cells, environments)
}
