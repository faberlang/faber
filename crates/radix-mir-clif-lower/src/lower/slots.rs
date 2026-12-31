//! Slots, references, constants and type facts: variable declaration, runtime and
//! function references, literal data, runtime calls, field/variant slots, element tags and bits.

use super::{
    AbiParam, AbiTy, ClType, DataDescription, DataId, Decline, FuncId, FuncRef, FunctionLower,
    InstBuilder, Linkage, Lowered, MemFlagsData, MirConstant, MirFunctionId, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirType, Module, ModuleState, NumericWidth, Primitive, Rep,
    RuntimeSymbol, Slot, Type, TypeId, TypeTable, Value, Variable, abi, convert, cranelift_error,
    resolve, rounds_f32, types,
};

/// Use the ISA pointer type for runtime pointer parameters.
fn abi_ty(ty: AbiTy, pointer: ClType) -> ClType {
    match ty {
        AbiTy::I8 => types::I8,
        AbiTy::I32 => types::I32,
        AbiTy::I64 => types::I64,
        AbiTy::F64 => types::F64,
        AbiTy::Ptr => pointer,
    }
}

impl ModuleState<'_> {
    /// Cache imports; only process `MAIN` omits the arena.
    pub(super) fn runtime_id(&mut self, symbol: &RuntimeSymbol) -> Lowered<FuncId> {
        if let Some(found) = self.runtime.get(symbol.name) {
            return Ok(*found);
        }
        let mut signature = self.module.make_signature();
        if symbol.name != abi::MAIN.name {
            signature.params.push(AbiParam::new(self.pointer));
        }
        for param in symbol.params {
            signature
                .params
                .push(AbiParam::new(abi_ty(*param, self.pointer)));
        }
        if let Some(ret) = symbol.ret {
            signature
                .returns
                .push(AbiParam::new(abi_ty(ret, self.pointer)));
        }
        let id = self
            .module
            .declare_function(symbol.name, Linkage::Import, &signature)
            .map_err(cranelift_error)?;
        self.runtime.insert(symbol.name, id);
        Ok(id)
    }

    /// Deduplicate text: native-endian `i64` byte length, then bytes, aligned to eight.
    pub(super) fn text_data(&mut self, bytes: &[u8]) -> Lowered<DataId> {
        if let Some(found) = self.texts.get(bytes) {
            return Ok(*found);
        }
        let id = self
            .module
            .declare_anonymous_data(false, false)
            .map_err(cranelift_error)?;
        let mut body = Vec::with_capacity(abi::TEXT_HEADER + bytes.len());
        body.extend_from_slice(&i64::try_from(bytes.len()).unwrap_or(0).to_ne_bytes());
        body.extend_from_slice(bytes);
        let mut description = DataDescription::new();
        description.define(body.into_boxed_slice());
        description.set_align(8);
        self.module
            .define_data(id, &description)
            .map_err(cranelift_error)?;
        self.texts.insert(bytes.to_vec(), id);
        Ok(id)
    }

    /// Deduplicate raw pointer/length bytes, without header or terminator.
    pub(super) fn string_data(&mut self, bytes: &[u8]) -> Lowered<DataId> {
        if let Some(found) = self.strings.get(bytes) {
            return Ok(*found);
        }
        let id = self
            .module
            .declare_anonymous_data(false, false)
            .map_err(cranelift_error)?;
        let mut description = DataDescription::new();
        description.define(bytes.to_vec().into_boxed_slice());
        self.module
            .define_data(id, &description)
            .map_err(cranelift_error)?;
        self.strings.insert(bytes.to_vec(), id);
        Ok(id)
    }
}

impl FunctionLower<'_, '_> {
    /// Use a dummy `i8` for unit so slot lookups remain total.
    pub(super) fn declare(&mut self, slot: Slot, rep: Rep, ty: MirType) {
        if rep == Rep::ByteRef {
            let kind = self.builder.declare_var(types::I64);
            let handle = self.builder.declare_var(types::I64);
            self.slots.declare_pair(slot, kind, handle, rep, ty);
            return;
        }
        if let Some(cl) = rep.cl_type() {
            let variable = self.builder.declare_var(cl);
            self.slots.declare_value(slot, variable, rep, ty);
            if let Some(bits) = super::wide_limbs::wide_rep_bits(rep) {
                self.declare_wide_stack_slot(slot, bits);
            }
            if rep == Rep::Tensor {
                self.device.roots.register_tensor_slot(slot);
            } else if rep == Rep::Tuple
                && super::device::tuple_tensor_payload(self.state.input.types, ty.semantic_id())
            {
                self.device.roots.register_tuple_slot(variable);
            }
        } else {
            let variable = self.builder.declare_var(types::I8);
            self.slots
                .declare_unit(slot, variable, variable.as_u32(), ty);
        }
    }

    /// Unit gives `None`; handles give placeholder zero for inactive slots.
    pub(super) fn zero(&mut self, rep: Rep) -> Option<Value> {
        match rep {
            Rep::Float => Some(self.builder.ins().f64const(0.0)),
            Rep::Bool => Some(self.builder.ins().iconst(types::I8, 0)),
            Rep::Int
            | Rep::Text
            | Rep::Regex
            | Rep::Match
            | Rep::Dec
            | Rep::Inf
            | Rep::WideInt(_)
            | Rep::Ins
            | Rep::Bits(_)
            | Rep::Complex
            | Rep::Pages
            | Rep::List
            | Rep::PackedBytes
            | Rep::Matrix
            | Rep::ByteView
            | Rep::Record
            | Rep::Opt
            | Rep::Map
            | Rep::Set
            | Rep::Func
            | Rep::Tuple
            | Rep::Tensor
            | Rep::ByteRef => Some(self.builder.ins().iconst(types::I64, 0)),
            Rep::Unit => None,
        }
    }

    /// Store an ABI carrier pair in its declared destination.
    pub(in crate::lower) fn define_byte_ref_result(
        &mut self,
        place: &MirPlace,
        kind: Value,
        handle: Value,
    ) -> Lowered<()> {
        let (kind_var, handle_var, rep) = self
            .slots
            .pair(Self::base_slot(place))
            .filter(|_| place.projections.is_empty())
            .ok_or_else(|| Decline::new("byte-list carrier result slot"))?;
        if rep != Rep::ByteRef {
            return Err(Decline::new("byte-list carrier result representation"));
        }
        self.builder.def_var(kind_var, kind);
        self.builder.def_var(handle_var, handle);
        Ok(())
    }

    /// Require declared function-local storage; missing slots decline.
    pub(super) fn slot(&self, slot: Slot) -> Lowered<(Variable, Rep)> {
        self.slots
            .get(slot)
            .ok_or_else(|| Decline::new(format!("undeclared storage slot {slot:?}")))
    }

    /// Require a whole place; projections need container operations.
    pub(super) fn place_slot(&self, place: &MirPlace) -> Lowered<(Variable, Rep)> {
        if !place.projections.is_empty() {
            return Err(Decline::new(format!(
                "place projection {:?} in a slot",
                place.projections.first()
            )));
        }
        match place.base {
            MirPlaceBase::Local(id) => self.slot(Slot::Local(id)),
            MirPlaceBase::Temp(id) => self.slot(Slot::Temp(id)),
        }
    }

    /// Cache a function-local import reference, not a module declaration ID.
    pub(super) fn runtime_ref(&mut self, symbol: &RuntimeSymbol) -> Lowered<FuncRef> {
        if let Some(found) = self.call_refs.runtime.get(symbol.name) {
            return Ok(*found);
        }
        let id = self.state.runtime_id(symbol)?;
        let reference = self
            .state
            .module
            .declare_func_in_func(id, self.builder.func);
        self.call_refs.runtime.insert(symbol.name, reference);
        Ok(reference)
    }

    /// Cache a reference, queuing newly discovered callees.
    pub(super) fn function_ref(&mut self, id: MirFunctionId) -> Lowered<FuncRef> {
        if let Some(found) = self.call_refs.functions.get(&id) {
            return Ok(*found);
        }
        let func_id = self.state.function_id(id)?;
        let reference = self
            .state
            .module
            .declare_func_in_func(func_id, self.builder.func);
        self.call_refs.functions.insert(id, reference);
        Ok(reference)
    }

    /// Unit gives no value; nil gives zero; large unsigned literals stay wide.
    pub(super) fn constant(&mut self, constant: &MirConstant) -> Lowered<(Option<Value>, Rep)> {
        Ok(match constant {
            MirConstant::Int(value) => (
                Some(self.builder.ins().iconst(types::I64, *value)),
                Rep::Int,
            ),
            MirConstant::UInt(value) => {
                if let Ok(value) = i64::try_from(*value) {
                    (Some(self.builder.ins().iconst(types::I64, value)), Rep::Int)
                } else {
                    let constant = self.wide_const(i128::from(*value));
                    self.int_carriers.record_huge_value(constant);
                    (Some(constant), Rep::Int)
                }
            }
            MirConstant::Rational { .. } => {
                return Err(crate::lower::decline_not_yet!(
                    "rational_constant",
                    "rational constant"
                ));
            }
            MirConstant::Magnus(digits) => {
                let text = self.text_literal(digits.as_bytes())?;
                let big = self.call_runtime(&abi::INF_DIGITS, &[text])?;
                (big, Rep::Inf)
            }
            MirConstant::Decimal { carrier, scale, .. } => {
                let carrier = self.builder.ins().iconst(types::I64, *carrier);
                let scale = self.builder.ins().iconst(types::I32, i64::from(*scale));
                let handle = self.call_runtime(&abi::DEC_STORED_SCALED, &[carrier, scale])?;
                (handle, Rep::Dec)
            }
            MirConstant::Float(value) => (Some(self.builder.ins().f64const(*value)), Rep::Float),
            MirConstant::Bool(value) => (
                Some(self.builder.ins().iconst(types::I8, i64::from(*value))),
                Rep::Bool,
            ),
            MirConstant::Unit => (None, Rep::Unit),
            MirConstant::Nil => (Some(self.builder.ins().iconst(types::I64, 0)), Rep::Opt),
            MirConstant::Function(id) => (Some(self.plain_function_value(*id)?), Rep::Func),
            MirConstant::Regex { pattern, flags } => {
                // Regex flags form an inline group; the pattern body is not string-decoded.
                let pattern = self.state.input.interner.resolve(*pattern).to_owned();
                let flags = flags.map(|flags| self.state.input.interner.resolve(flags).to_owned());
                let mapped: String = flags
                    .iter()
                    .flat_map(|flags| flags.chars())
                    .filter(|flag| matches!(flag, 'i' | 'm' | 's' | 'u' | 'U' | 'x'))
                    .collect();
                let text = if mapped.is_empty() {
                    pattern
                } else {
                    format!("(?{mapped}){pattern}")
                };
                let literal = self.text_literal(text.as_bytes())?;
                let program = self.call_runtime(&abi::REGEX_LITERAL, &[literal])?;
                (program, Rep::Regex)
            }
            MirConstant::String(symbol) => {
                let text = radix_lexer::string_literal::decode_textus_literal(
                    self.state.input.interner.resolve(*symbol),
                );
                (Some(self.text_literal(text.as_bytes())?), Rep::Text)
            }
            // An ascii literal has its own escape set (`\'` among them).
            MirConstant::Ascii(symbol) => {
                let text = radix_lexer::ascii_literal::decode_ascii_literal(
                    self.state.input.interner.resolve(*symbol),
                )
                .map_err(|_| {
                    crate::lower::decline_not_yet!("ascii_literal_escape", "ascii literal escape")
                })?;
                (Some(self.text_literal(text.as_bytes())?), Rep::Text)
            }
            MirConstant::Bytes(bytes) => {
                let cap = self.builder.ins().iconst(types::I64, bytes.len() as i64);
                let list = self
                    .call_runtime(&abi::PACKED_BYTE_LIST_WITH_CAPACITY, &[cap])?
                    .ok_or_else(|| Decline::new("octeti list"))?;
                for &byte in bytes {
                    let byte_val = self.builder.ins().iconst(types::I8, i64::from(byte));
                    self.inline_packed_byte_list_push(list, byte_val)?;
                }
                (Some(list), Rep::PackedBytes)
            }
            _ => return Err(crate::lower::decline_not_yet!("constant", "constant")),
        })
    }

    /// Integer literals supply raw bits; other constants decline.
    pub(super) fn bits_constant(&mut self, constant: &MirConstant) -> Lowered<Value> {
        let pattern = match constant {
            MirConstant::Int(literal) => *literal,
            MirConstant::UInt(literal) => i64::from_ne_bytes(literal.to_ne_bytes()),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "bits_constant",
                    "bits constant"
                ));
            }
        };
        Ok(self.builder.ins().iconst(types::I64, pattern))
    }

    /// Headered text address, not raw pointer/length bytes.
    pub(super) fn text_literal(&mut self, bytes: &[u8]) -> Lowered<Value> {
        let data = self.state.text_data(bytes)?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        Ok(self.builder.ins().symbol_value(self.state.pointer, global))
    }

    /// Prepend arena; void gives `None`. Panics before arena binding.
    ///
    /// The calls that can collect tensors publish this function's tensors first.
    pub(super) fn call_runtime(
        &mut self,
        symbol: &RuntimeSymbol,
        args: &[Value],
    ) -> Lowered<Option<Value>> {
        if abi::device::collects_tensors(symbol) {
            self.publish_tensors();
        }
        self.call_unrooted(symbol, args)
    }

    /// A runtime call that never collects, so it needs no publication.
    pub(super) fn call_unrooted(
        &mut self,
        symbol: &RuntimeSymbol,
        args: &[Value],
    ) -> Lowered<Option<Value>> {
        let reference = self.runtime_ref(symbol)?;
        let mut values = Vec::with_capacity(args.len() + 1);
        values.push(self.abi.arena());
        values.extend_from_slice(args);
        let call = self.builder.ins().call(reference, &values);
        Ok(self.builder.inst_results(call).first().copied())
    }

    /// Call a plain libm unary `f64 -> f64` function by its C name. Unlike
    /// host runtime calls it takes no arena argument; the kernel lowering
    /// imports the same names, and `jit_libcall_symbols` vouches for their
    /// addresses (AOT links them through libm).
    pub(super) fn call_libm_unary(&mut self, name: &'static str, arg: Value) -> Lowered<Value> {
        let reference = self.libm_unary_ref(name)?;
        let call = self.builder.ins().call(reference, &[arg]);
        self.builder
            .inst_results(call)
            .first()
            .copied()
            .ok_or_else(|| Decline::new("libm result"))
    }

    /// Declare and cache an imported unary `f64 -> f64` function under its
    /// plain libm name; host runtime declarations prepend the arena, this
    /// does not.
    pub(super) fn libm_unary_ref(&mut self, name: &'static str) -> Lowered<FuncRef> {
        if let Some(found) = self.call_refs.runtime.get(name) {
            return Ok(*found);
        }
        let mut signature = self.state.module.make_signature();
        signature.params.push(AbiParam::new(types::F64));
        signature.returns.push(AbiParam::new(types::F64));
        let id = self
            .state
            .module
            .declare_function(name, Linkage::Import, &signature)
            .map_err(cranelift_error)?;
        let reference = self
            .state
            .module
            .declare_func_in_func(id, self.builder.func);
        self.call_refs.runtime.insert(name, reference);
        Ok(reference)
    }

    /// Identify base storage independently of projections.
    pub(super) fn base_slot(place: &MirPlace) -> Slot {
        match place.base {
            MirPlaceBase::Local(id) => Slot::Local(id),
            MirPlaceBase::Temp(id) => Slot::Temp(id),
        }
    }

    /// The type a collection operation acts on: reference wrappers (`mut mut list<int> x ← b`
    /// carries its list behind one) and aliases stripped, so a borrowed local is lowered
    /// by the shape of its referent.
    pub(super) fn referent(&self, ty: MirType) -> &Type {
        let mut id = ty.semantic_id();
        loop {
            match resolve(self.state.input.types, id) {
                Type::Ref(_, inner) => id = *inner,
                other => return other,
            }
        }
    }

    /// List/vector/octet element type; unsupported types decline.
    pub(super) fn element_type(&self, list: MirType) -> Lowered<MirType> {
        match self.referent(list) {
            Type::Array(element)
            | Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::Queue(element)
            | Type::Stack(element)
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. }
            | Type::Vector(element, _)
            | Type::Matrix(element, _)
            | Type::Tensor(element, _) => Ok(MirType::semantic(*element)),
            Type::BoundedBytes { .. } | Type::Primitive(Primitive::Bytes) => {
                convert::byte_element(self.state.input.types)
                    .map(MirType::semantic)
                    .ok_or_else(|| Decline::new("byte buffer element"))
            }
            _ => Err(Decline::new("index of a non-list")),
        }
    }

    /// Require a map or ledger and recover semantic key/value types.
    pub(super) fn map_types(&self, ty: MirType) -> Lowered<(MirType, MirType)> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::Map(key, value) | Type::Ledger(key, value) => {
                Ok((MirType::semantic(*key), MirType::semantic(*value)))
            }
            _ => Err(Decline::new("key access of a non-map")),
        }
    }

    /// Require nominal struct identity for metadata lookup.
    pub(super) fn struct_def(&self, ty: MirType) -> Lowered<radix_hir::DefId> {
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::Struct(def) => Ok(*def),
            Type::Applied(base, _) => self.struct_def(MirType::semantic(*base)),
            _ => Err(Decline::new("field of a non-genus")),
        }
    }

    /// Sort field spellings for stable anonymous layout; non-records give `None`.
    pub(super) fn anonymous_fields(&self, ty: MirType) -> Option<Vec<(String, TypeId)>> {
        let Type::Record(fields) = resolve(self.state.input.types, ty.semantic_id()) else {
            return None;
        };
        let mut named: Vec<(String, TypeId)> = fields
            .iter()
            .map(|(name, ty)| (self.state.input.interner.resolve(*name).to_owned(), *ty))
            .collect();
        named.sort_by(|a, b| a.0.cmp(&b.0));
        Some(named)
    }

    /// Find field position/type for anonymous, nominal or shared-enum fields.
    pub(super) fn field_slot(
        &self,
        ty: MirType,
        name: radix_lexer::Symbol,
    ) -> Lowered<(usize, MirType)> {
        if let Some(fields) = self.anonymous_fields(ty) {
            let wanted = self.state.input.interner.resolve(name);
            let index = fields
                .iter()
                .position(|(field, _)| field == wanted)
                .ok_or_else(|| Decline::new("unknown field"))?;
            return Ok((index, MirType::semantic(fields[index].1)));
        }
        if let Type::Enum(def) = resolve(self.state.input.types, ty.semantic_id()) {
            return self.shared_field_slot(*def, name);
        }
        let def = self.struct_def(ty)?;
        let meta = self.state.input.structs;
        let index = meta
            .order
            .get(&def)
            .and_then(|order| order.iter().position(|field| *field == name))
            .ok_or_else(|| Decline::new("unknown field"))?;
        let field_ty = meta
            .fields
            .get(&def)
            .and_then(|fields| fields.get(&name))
            .copied()
            .ok_or_else(|| Decline::new("unknown field"))?;
        let field_ty =
            if let Type::Applied(_, args) = resolve(self.state.input.types, ty.semantic_id()) {
                let params = meta
                    .type_params
                    .get(&def)
                    .ok_or_else(|| Decline::new("applied struct parameters missing"))?;
                if params.len() != args.len() {
                    return Err(Decline::new("applied struct argument count mismatch"));
                }
                let mut bindings = radix_mir_core::MirGenericBindings::default();
                let mut shapes = radix_mir_core::generic::MirShapeBindings::default();
                for (param, arg) in params.iter().zip(args) {
                    match arg {
                        radix_types::AppliedArg::Type(id) => {
                            bindings.insert(*param, MirType::semantic(*id));
                        }
                        radix_types::AppliedArg::Size(index) => {
                            shapes.insert(*param, *index);
                        }
                        radix_types::AppliedArg::Policy(_) => {}
                    }
                }
                let index = self.state.existing_type_index.get_or_init(|| {
                    radix_mir_core::generic::ExistingTypeIndex::build(self.state.input.types)
                });
                radix_mir_core::generic::instantiate_existing_generic_type_with_index(
                    self.state.input.types,
                    field_ty,
                    &bindings,
                    &shapes,
                    radix_lexer::Span::default(),
                    index,
                )
                .map_err(|error| Decline::new(error.message))?
            } else {
                field_ty
            };
        Ok((index, field_ty))
    }

    /// Require matching variant positions; skip missing orders, use first type.
    pub(super) fn shared_field_slot(
        &self,
        enum_def: radix_hir::DefId,
        name: radix_lexer::Symbol,
    ) -> Lowered<(usize, MirType)> {
        let meta = self.state.input.structs;
        let variants = meta
            .enum_variants
            .get(&enum_def)
            .ok_or_else(|| Decline::new("field of a non-genus"))?;
        let mut found: Option<(usize, MirType)> = None;
        for variant in variants {
            let Some(order) = meta.order.get(variant) else {
                continue;
            };
            let Some(position) = order.iter().position(|field| *field == name) else {
                return Err(Decline::new("field absent from a variant"));
            };
            let field_ty = self.variant_slot(*variant, name)?.1;
            match found {
                None => found = Some((position, field_ty)),
                Some((seen, _)) if seen == position => {}
                Some(_) => {
                    return Err(crate::lower::decline_not_yet!(
                        "shared_field_at_differing_positions",
                        "shared field at differing positions"
                    ));
                }
            }
        }
        found.ok_or_else(|| Decline::new("unknown field"))
    }

    /// Require both field order/type maps; return zero-based index/type.
    pub(super) fn variant_slot(
        &self,
        variant: radix_hir::DefId,
        name: radix_lexer::Symbol,
    ) -> Lowered<(usize, MirType)> {
        let meta = self.state.input.structs;
        let index = meta
            .order
            .get(&variant)
            .and_then(|order| order.iter().position(|field| *field == name))
            .ok_or_else(|| Decline::new("unknown variant field"))?;
        let field_ty = meta
            .fields
            .get(&variant)
            .and_then(|fields| fields.get(&name))
            .copied()
            .ok_or_else(|| Decline::new("unknown variant field"))?;
        Ok((index, field_ty))
    }

    /// Resolve a variant field through the generic enum application that contains it.
    pub(super) fn variant_slot_for_type(
        &self,
        parent: MirType,
        variant: radix_hir::DefId,
        name: radix_lexer::Symbol,
    ) -> Lowered<(usize, MirType)> {
        let (index, field_ty) = self.variant_slot(variant, name)?;
        let Type::Applied(base, args) = resolve(self.state.input.types, parent.semantic_id())
        else {
            if matches!(
                resolve(self.state.input.types, field_ty.semantic_id()),
                Type::Param(_)
            ) {
                return Err(Decline::new("uninstantiated variant field"));
            }
            return Ok((index, field_ty));
        };
        let Type::Enum(enum_def) = resolve(self.state.input.types, *base) else {
            if matches!(
                resolve(self.state.input.types, field_ty.semantic_id()),
                Type::Param(_)
            ) {
                return Err(Decline::new("uninstantiated variant field on non-enum"));
            }
            return Ok((index, field_ty));
        };
        if !self
            .state
            .input
            .structs
            .enum_variants
            .get(enum_def)
            .is_some_and(|variants| variants.contains(&variant))
        {
            if matches!(
                resolve(self.state.input.types, field_ty.semantic_id()),
                Type::Param(_)
            ) {
                return Err(Decline::new("variant does not belong to applied enum"));
            }
            return Ok((index, field_ty));
        }
        let params = self
            .state
            .input
            .structs
            .enum_type_params
            .get(enum_def)
            .ok_or_else(|| Decline::new("applied enum parameters missing"))?;
        if params.len() != args.len() {
            return Err(Decline::new("applied enum argument count mismatch"));
        }
        let mut bindings = radix_mir_core::MirGenericBindings::default();
        let mut shapes = radix_mir_core::generic::MirShapeBindings::default();
        for (param, arg) in params.iter().zip(args) {
            match arg {
                radix_types::AppliedArg::Type(id) => {
                    bindings.insert(*param, MirType::semantic(*id));
                }
                radix_types::AppliedArg::Size(index) => {
                    shapes.insert(*param, *index);
                }
                radix_types::AppliedArg::Policy(_) => {}
            }
        }
        let type_index = self.state.existing_type_index.get_or_init(|| {
            radix_mir_core::generic::ExistingTypeIndex::build(self.state.input.types)
        });
        let field_ty = radix_mir_core::generic::instantiate_existing_generic_type_with_index(
            self.state.input.types,
            field_ty,
            &bindings,
            &shapes,
            radix_lexer::Span::default(),
            type_index,
        )
        .map_err(|error| Decline::new(error.message))?;
        if matches!(
            resolve(self.state.input.types, field_ty.semantic_id()),
            Type::Param(_)
        ) {
            return Err(Decline::new(
                "uninstantiated variant field after substitution",
            ));
        }
        Ok((index, field_ty))
    }

    /// Recover projected type; tuple indices must be constant.
    pub(super) fn projected_type(
        &self,
        ty: MirType,
        projection: &MirProjection,
    ) -> Lowered<MirType> {
        match projection {
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                match resolve(self.state.input.types, ty.semantic_id()) {
                    Type::Map(_, value) | Type::Ledger(_, value) => Ok(MirType::semantic(*value)),
                    Type::Tensor(element, _) => Ok(MirType::semantic(*element)),
                    Type::Point(space_ref)
                        if super::is_compact_point_space_ref(self.state.input.types, space_ref) =>
                    {
                        let fields = super::mapping_point_fields(self.state.input.types)
                            .ok_or_else(|| Decline::new("mapping point payload type"))?;
                        let index = super::mapping_point_index(index)
                            .ok_or_else(|| Decline::new("mapping point index"))?;
                        Ok(MirType::semantic(fields[index]))
                    }
                    Type::Point(space_ref)
                        if super::dependent_sum_point_fields(self.state.input.types, space_ref)
                            .is_some() =>
                    {
                        let fields =
                            super::dependent_sum_point_fields(self.state.input.types, space_ref)
                                .ok_or_else(|| Decline::new("dependent sum point payload type"))?;
                        let index = super::mapping_point_index(index)
                            .ok_or_else(|| Decline::new("dependent sum point index"))?;
                        Ok(MirType::semantic(fields[index]))
                    }
                    Type::Tuple(_) => match radix_mir_core::ty::tuple_index_projection(
                        index,
                        ty,
                        self.state.input.types,
                    ) {
                        Ok(Some((_, element))) => Ok(element),
                        Ok(None) | Err(_) => Err(Decline::new("tuple index")),
                    },
                    _ => self.element_type(ty),
                }
            }
            MirProjection::VectorLane(_) | MirProjection::MatrixCell { .. } => {
                self.element_type(ty)
            }
            MirProjection::ComplexPart(_) => self
                .state
                .input
                .types
                .complex_component(ty.semantic_id())
                .map(MirType::semantic)
                .ok_or_else(|| Decline::new("complex part base type")),
            MirProjection::Field(name) if self.message_projection(ty, *name) => Ok(
                MirType::semantic(self.state.input.types.primitive(Primitive::String)),
            ),
            MirProjection::Field(name) => {
                if let Type::Point(space_ref) = resolve(self.state.input.types, ty.semantic_id())
                    && let Some(axes) = self.state.input.types.space_ref_axes(space_ref)
                    && let Some((_, axis_ty)) =
                        axes.into_iter().find(|(axis_name, _)| *axis_name == *name)
                {
                    return Ok(MirType::semantic(axis_ty));
                }
                Ok(self.field_slot(ty, *name)?.1)
            }
            MirProjection::VariantField { variant, field } => {
                Ok(self.variant_slot_for_type(ty, *variant, *field)?.1)
            }
            MirProjection::ClosureCapture {
                environment,
                source,
            } => Ok(self.capture_slot(*environment, *source)?.1),
            MirProjection::SharedCell => Ok(ty),
        }
    }

    /// Only text, validated built-in fault enums, and unions of those have this projection.
    pub(super) fn message_projection(&self, ty: MirType, name: radix_lexer::Symbol) -> bool {
        if self.state.input.interner.resolve(name) != radix_mir_core::HANDLER_MESSAGE_FIELD {
            return false;
        }
        let is_carrier = |id| match resolve(self.state.input.types, id) {
            Type::Primitive(Primitive::String) => true,
            Type::Enum(def) => self.state.input.structs.is_builtin_fault_enum(*def),
            _ => false,
        };
        match resolve(self.state.input.types, ty.semantic_id()) {
            Type::Union(members) => !members.is_empty() && members.iter().all(|id| is_carrier(*id)),
            _ => is_carrier(ty.semantic_id()),
        }
    }

    /// Apply projections to semantic types, not overridden carriers.
    pub(super) fn place_type(&self, place: &MirPlace) -> Lowered<MirType> {
        let mut ty = self
            .slots
            .ty(Self::base_slot(place))
            .ok_or_else(|| Decline::new("undeclared storage slot"))?;
        for projection in &place.projections {
            ty = self.projected_type(ty, projection)?;
        }
        Ok(ty)
    }

    /// Recover the semantic type of a place, temporary, or defined MIR value.
    pub(super) fn operand_type(&self, operand: &MirOperand) -> Lowered<MirType> {
        match operand {
            MirOperand::Place(place) => self.place_type(place),
            MirOperand::Temp(id) => self
                .slots
                .ty(Slot::Temp(*id))
                .ok_or_else(|| Decline::new("undeclared storage slot")),
            MirOperand::Value(id) => self
                .cfg
                .value_ty(*id)
                .ok_or_else(|| Decline::new("value used before definition")),
            _ => Err(Decline::new("operand type unknown")),
        }
    }

    /// Runtime tag; tuple handles retain a separate tag for typed recursive display.
    pub(super) fn element_tag(rep: Rep) -> Lowered<i64> {
        Ok(match rep {
            Rep::Int => abi::TAG_INT,
            Rep::Float => abi::TAG_FLOAT,
            Rep::Bool => abi::TAG_BOOL,
            Rep::Text => abi::TAG_TEXT,
            Rep::Regex => abi::TAG_REGEX,
            Rep::Match => abi::TAG_MATCH,
            Rep::Dec => abi::TAG_DEC,
            Rep::Inf => abi::TAG_INF,
            Rep::WideInt(_) => abi::TAG_WIDE_INT,
            Rep::Ins => abi::TAG_INS,
            Rep::Bits(width) => abi::bits_tag(width),
            Rep::Pages => abi::TAG_PAGES,
            Rep::Complex => abi::TAG_COMPLEX,
            Rep::List | Rep::Func | Rep::Tuple => abi::TAG_LIST,
            Rep::PackedBytes => abi::TAG_PACKED_BYTES,
            Rep::Matrix => abi::TAG_MATRIX,
            Rep::ByteView => return Err(Decline::new("byte view list element")),
            // Neither word of a borrowed carrier alone is a list element.
            Rep::ByteRef => return Err(Decline::new("byte-list carrier list element")),
            Rep::Record => abi::TAG_STRUCT,
            Rep::Opt => abi::TAG_OPT,
            Rep::Map | Rep::Set => abi::TAG_MAP,
            Rep::Tensor => abi::TAG_TENSOR,
            Rep::Unit => return Err(Decline::new("unit list element")),
        })
    }

    /// Narrow float tags preserve runtime display/ordering width; unsigned 64-bit integers
    /// carry `TAG_U64` so display and formatting print values above `i64::MAX` exactly.
    pub(super) fn cell_tag(table: &TypeTable, rep: Rep, ty: MirType) -> Lowered<i64> {
        let resolved = resolve(table, ty.semantic_id());
        if rep == Rep::Int {
            if let Type::Bits(width) = resolved
                && !width.is_wide()
            {
                return Ok(abi::bits_tag(*width));
            }
            if super::is_trapping_u64(resolved)
                || matches!(
                    resolved,
                    Type::ModularWord(NumericWidth::U64)
                        | Type::SaturatingWord(NumericWidth::U64)
                        | Type::RangedInt {
                            width: NumericWidth::U64,
                            ..
                        }
                        | Type::WitnessRangedInt {
                            width: NumericWidth::U64,
                            ..
                        }
                )
            {
                return Ok(abi::TAG_U64);
            }
        }
        if matches!(resolve(table, ty.semantic_id()), Type::Ledger(..)) {
            return Ok(abi::TAG_LEDGER);
        }
        Ok(match rep {
            Rep::Unit => abi::TAG_UNIT,
            Rep::Float if rounds_f32(table, ty) => abi::TAG_FLOAT32,
            Rep::Tuple
                if matches!(
                    resolve(table, ty.semantic_id()),
                    Type::Tuple(_) | Type::Point(_)
                ) =>
            {
                abi::TAG_TUPLE
            }
            rep => Self::element_tag(rep)?,
        })
    }

    /// Materialize the width-aware tag as ABI `i32`.
    pub(super) fn cell_tag_value(&mut self, rep: Rep, ty: MirType) -> Lowered<Value> {
        let tag = Self::cell_tag(self.state.input.types, rep, ty)?;
        Ok(self.builder.ins().iconst(types::I32, tag))
    }

    /// Encode float/bool payloads as 64 bits.
    ///
    /// A tensor handle encoded as an aggregate payload is pinned: the aggregate lives in the
    /// arena, which nothing frees during a run, and the collector does not scan it. A transient
    /// argument list uses [`Self::element_bits_unpinned`].
    pub(super) fn element_bits(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        if rep == Rep::ByteRef {
            return Err(Decline::new("byte-list carrier scalar payload"));
        }
        if rep == Rep::Tensor {
            self.call_unrooted(&abi::device::TENSOR_PIN, &[value])
                .expect("tensor pin symbol");
        } else if super::wide_limbs::is_wide_rep(rep) {
            return self
                .call_runtime(&abi::WIDE_LIMBS_BOX, &[value])?
                .ok_or_else(|| Decline::new("wide payload box result"));
        }
        self.element_bits_unpinned(value, rep)
    }

    /// Encode a payload that is not stored in a long-lived aggregate.
    pub(super) fn element_bits_unpinned(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        if rep == Rep::ByteRef {
            return Err(Decline::new("byte-list carrier scalar payload"));
        }
        Ok(match rep {
            Rep::Float => self
                .builder
                .ins()
                .bitcast(types::I64, MemFlagsData::new(), value),
            Rep::Bool => self.builder.ins().uextend(types::I64, value),
            _ => value,
        })
    }

    /// Decode payload bits using the static carrier.
    pub(super) fn element_value(&mut self, bits: Value, rep: Rep) -> Value {
        match rep {
            Rep::Float => self
                .builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), bits),
            Rep::Bool => self.builder.ins().ireduce(types::I8, bits),
            _ => bits,
        }
    }
}
