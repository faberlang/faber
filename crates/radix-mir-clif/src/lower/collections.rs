use super::{
    Decline, FloatCC, FunctionLower, InstBuilder, IntCC, Lowered, MemFlagsData, MirAggregate,
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinaryMathFunction,
    MirBuiltinEdgePolicy, MirCollectionOp, MirLiftOp, MirMathFunction, MirNamedOperand, MirOperand,
    MirPlace, MirProjection, MirRuntimeCall, MirShapeCheck, MirType, Module, NumericWidth,
    Primitive, Rep, RuntimeSymbol, Type, TypeId, TypeTable, Value, abi, convert,
    dense_vector_lanes, lift, optional_tensor_kind_code, packed_tensor_kind_code,
    record_tensor_kind_code, rep_of, resolve, tensor_kind_code, tensor_store_kind_code, trap_text,
    types,
};

impl FunctionLower<'_, '_> {
    /// Preserve item order; spread requires lists, destination a whole slot.
    pub(super) fn construct_array(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        // EDGE: a list literal in a `value` slot (a leaf opener such as `[port ↦ value]`) is
        // typed `value` itself. Its items are already `value`; the built list is boxed as one.
        let open_literal = matches!(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            Type::Primitive(Primitive::Valor)
        );
        let element = if open_literal {
            aggregate.ty
        } else {
            self.element_type(aggregate.ty)?
        };
        let element_rep = rep_of(self.state.input.types, element)?;
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("list fields"));
        };
        if aggregate.kind == MirAggregateKind::Matrix {
            self.matrix_construct_cells(aggregate.ty, items)?;
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for item in items {
            match item {
                MirAggregateItem::Operand(operand) => {
                    let (value, rep) = self.element_operand(operand, element)?;
                    let tag = self.cell_tag_value(element_rep, element)?;
                    let bits = self.element_bits(value, rep);
                    self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
                }
                MirAggregateItem::Spread(operand) => {
                    let (source, rep) = self.scalar(operand)?;
                    if rep != Rep::List {
                        return Err(Decline::new("spread of a non-list"));
                    }
                    self.call_runtime(&abi::LIST_EXTEND, &[list, source])?;
                }
            }
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if open_literal {
            if slot_rep != Rep::Opt {
                return Err(Decline::new("open list destination representation"));
            }
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
            let boxed = self
                .call_runtime(&abi::DYN_BOX, &[tag, list])?
                .ok_or_else(|| Decline::new("open list box result"))?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        if slot_rep != Rep::List {
            return Err(Decline::new("list destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Require exact heterogeneous arity; tuple spreads decline.
    pub(super) fn construct_tuple(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let Type::Tuple(elements) = resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(crate::lower::decline_not_yet!("tuple_type", "tuple type"));
        };
        let elements = elements.clone();
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("tuple fields"));
        };
        if items.len() != elements.len() {
            return Err(Decline::new("tuple arity"));
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for (item, element) in items.iter().zip(elements) {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(crate::lower::decline_not_yet!(
                    "tuple_spread",
                    "tuple spread"
                ));
            };
            let element_ty = MirType::semantic(element);
            let (value, rep) = self.element_operand(operand, element_ty)?;
            let tag = self.cell_tag_value(rep, element_ty)?;
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tuple {
            return Err(Decline::new("tuple destination representation"));
        }
        self.define_slot(variable, list);
        Ok(())
    }

    /// Integer `[start, end, inclusive]`; reversed bounds trap.
    pub(super) fn construct_interval(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let MirAggregateKind::Interval { inclusive } = aggregate.kind else {
            return Err(Decline::new("interval kind"));
        };
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("interval fields"));
        };
        let (start, end, step) = match items.as_slice() {
            [
                MirAggregateItem::Operand(start),
                MirAggregateItem::Operand(end),
            ] => (start, end, None),
            [
                MirAggregateItem::Operand(start),
                MirAggregateItem::Operand(end),
                MirAggregateItem::Operand(step),
            ] => (start, end, Some(step)),
            _ => return Err(Decline::new("interval fields")),
        };
        let (start, start_rep) = self.scalar(start)?;
        let (end, end_rep) = self.scalar(end)?;
        if start_rep != Rep::Int || end_rep != Rep::Int {
            return Err(Decline::new("interval bound representation"));
        }
        let stride = if let Some(step) = step {
            let (step, step_rep) = self.scalar(step)?;
            if step_rep != Rep::Int {
                return Err(Decline::new("interval step representation"));
            }
            let zero = self.builder.ins().iconst(types::I64, 0);
            let invalid = self
                .builder
                .ins()
                .icmp(IntCC::SignedLessThanOrEqual, step, zero);
            self.trap_if(invalid, trap_text::INTERVAL_STEP)?;
            Some(step)
        } else {
            None
        };
        if stride.is_none() {
            let reversed = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThan, start, end);
            self.trap_if(reversed, trap_text::INTERVAL_BOUNDS_MONOTONIC)?;
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        let flag = self.builder.ins().iconst(types::I64, i64::from(inclusive));
        for (rep, bits) in [(Rep::Int, start), (Rep::Int, end), (Rep::Bool, flag)] {
            let tag = self
                .builder
                .ins()
                .iconst(types::I32, Self::element_tag(rep)?);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, bits])?;
        }
        if let Some(stride) = stride {
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
            self.call_runtime(&abi::LIST_PUSH, &[list, tag, stride])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tuple {
            return Err(Decline::new("interval destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Build maps/sets/open objects; set values are dummy zeros.
    pub(super) fn construct_map(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let is_set = aggregate.kind == MirAggregateKind::Set;
        let dynamic = matches!(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            Type::Primitive(Primitive::Json | Primitive::Valor)
        );
        // Ledgers share the tagged map carrier, but retain ordered equality/display at runtime.
        let kind = if matches!(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            Type::Ledger(..)
        ) {
            abi::MAP_KIND_LEDGER
        } else {
            i64::from(is_set)
        };
        let flag = self.builder.ins().iconst(types::I32, kind);
        let map = self
            .call_runtime(&abi::MAP_NEW, &[flag])?
            .ok_or_else(|| Decline::new("map new result"))?;
        if is_set {
            let element = match resolve(self.state.input.types, aggregate.ty.semantic_id()) {
                Type::Set(element) => MirType::semantic(*element),
                _ => return Err(crate::lower::decline_not_yet!("set_type", "set type")),
            };
            let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                return Err(Decline::new("set fields"));
            };
            for item in items {
                let MirAggregateItem::Operand(operand) = item else {
                    return Err(crate::lower::decline_not_yet!("set_spread", "set spread"));
                };
                let (value, rep) = self.element_operand(operand, element)?;
                let tag = self.cell_tag_value(rep, element)?;
                let bits = self.element_bits(value, rep);
                let zero_tag = self.builder.ins().iconst(types::I32, 0);
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::MAP_SET, &[map, tag, bits, zero_tag, zero])?;
            }
        } else {
            let (key_ty, value_ty) = if dynamic {
                (
                    MirType::semantic(self.state.input.types.primitive(Primitive::Textus)),
                    aggregate.ty,
                )
            } else {
                self.map_types(aggregate.ty)?
            };
            let MirAggregateFields::Keyed(entries) = &aggregate.fields else {
                return Err(Decline::new("map fields"));
            };
            for entry in entries {
                let (key, key_rep) = self.element_operand(&entry.key, key_ty)?;
                let (value, value_rep) = self.element_operand(&entry.value, value_ty)?;
                let key_tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                let value_tag = self.cell_tag_value(value_rep, value_ty)?;
                let value = self.element_bits(value, value_rep);
                self.call_runtime(&abi::MAP_SET, &[map, key_tag, key, value_tag, value])?;
            }
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if dynamic && slot_rep == Rep::Opt && !is_set {
            let boxed = self.wrap_some(map, Rep::Map)?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        if slot_rep != (if is_set { Rep::Set } else { Rep::Map }) {
            return Err(Decline::new("map destination representation"));
        }
        self.builder.def_var(variable, map);
        Ok(())
    }

    /// Use sorted-name layout; every field needs a value.
    pub(super) fn construct_anonymous(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let MirAggregateFields::Named(supplied) = &aggregate.fields else {
            return Err(Decline::new("record fields"));
        };
        let fields = self
            .anonymous_fields(aggregate.ty)
            .ok_or_else(|| Decline::new("record type"))?;
        let name = self.text_literal(b"")?;
        let variant_flag = self.builder.ins().iconst(types::I32, 0);
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
            .ok_or_else(|| Decline::new("record new result"))?;
        for item in supplied {
            let field = self.state.input.interner.resolve(item.name);
            let (position, (_, field_ty)) = fields
                .iter()
                .enumerate()
                .find(|(_, (name, _))| name == field)
                .ok_or_else(|| Decline::new("record field missing from type"))?;
            let field_ty = MirType::semantic(*field_ty);
            let (value, rep) = self.element_operand(&item.value, field_ty)?;
            let position = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let text = self.text_literal(field.as_bytes())?;
            let tag = self.cell_tag_value(rep, field_ty)?;
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::RECORD_SET, &[record, position, text, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("record destination representation"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Use metadata field order; omitted optionals become none.
    pub(super) fn construct_struct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        if aggregate.kind == MirAggregateKind::Record {
            return self.construct_anonymous(destination, aggregate);
        }
        let (def, variant) = match aggregate.kind {
            MirAggregateKind::Struct(def) => (def, false),
            MirAggregateKind::EnumVariant(def) => (def, true),
            _ => return Err(Decline::new("struct kind")),
        };
        let supplied: &[MirNamedOperand] = match &aggregate.fields {
            MirAggregateFields::Named(supplied) => supplied,
            MirAggregateFields::Ordered(items) if items.is_empty() => &[],
            _ => return Err(Decline::new("struct fields")),
        };
        let meta = self.state.input.structs;
        let order = match meta.order.get(&def) {
            Some(order) => order.clone(),
            None if variant => Vec::new(),
            None => return Err(Decline::new("unknown genus")),
        };
        let name = meta
            .names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        let name = self.text_literal(name.as_bytes())?;
        let variant_flag = self.builder.ins().iconst(types::I32, i64::from(variant));
        let record = self
            .call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
            .ok_or_else(|| Decline::new("record new result"))?;
        for (position, field) in order.iter().enumerate() {
            let field_ty = if variant {
                self.variant_slot_for_type(aggregate.ty, def, *field)?.1
            } else {
                self.field_slot(aggregate.ty, *field)?.1
            };
            let (value, rep) = match supplied.iter().find(|item| item.name == *field) {
                Some(_) if variant && rep_of(self.state.input.types, field_ty)? == Rep::Unit => {
                    (self.builder.ins().iconst(types::I64, 0), Rep::Unit)
                }
                Some(item) => self.element_operand(&item.value, field_ty)?,
                None if rep_of(self.state.input.types, field_ty)? == Rep::Opt => {
                    (self.builder.ins().iconst(types::I64, 0), Rep::Opt)
                }
                None => return Err(Decline::new("genus field without a value")),
            };
            let position = self.builder.ins().iconst(
                types::I64,
                i64::try_from(position).map_err(|_| Decline::new("field index"))?,
            );
            let text = self.state.input.interner.resolve(*field).to_owned();
            let text = self.text_literal(text.as_bytes())?;
            let tag = self.cell_tag_value(rep, field_ty)?;
            let bits = self.element_bits(value, rep);
            self.call_runtime(&abi::RECORD_SET, &[record, position, text, tag, bits])?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("genus destination representation"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Dispatch lifts then carrier families. Helpers check arity/carriers; discarding destinations
    /// retains effects, not values.
    pub(super) fn collection_op(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("collection arity"));
        };
        if let Some(lift) = lift::list_lift(op) {
            return self.list_lift(destination, lift, args);
        }
        let (handle, rep) = self.scalar(receiver)?;
        self.collection_scalar(destination, op, args, receiver, handle, rep)
    }

    /// Numeric methods precede nonnumeric dispatch.
    pub(super) fn collection_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Tensor) => {
                let count = self.call_runtime(&abi::device::TENSOR_LENGTH, &[handle])?;
                self.finish_collection(destination, (count, Rep::Int))
            }
            (MirCollectionOp::TensorMax | MirCollectionOp::TensorMin, Rep::Tensor) => {
                if !(1..=2).contains(&args.len()) {
                    return Err(Decline::new("tensor extremum arity"));
                }
                let identity = if let Some(identity) = args.get(1) {
                    let float =
                        MirType::semantic(self.state.input.types.primitive(Primitive::Fractus));
                    let (value, rep) = self.element_operand(identity, float)?;
                    self.wrap_some(value, rep)?
                } else {
                    self.builder.ins().iconst(types::I64, 0)
                };
                let maximum = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(op == MirCollectionOp::TensorMax));
                let result = self
                    .call_runtime(&abi::device::TENSOR_EXTREMUM, &[handle, maximum, identity])?
                    .ok_or_else(|| Decline::new("tensor extremum result"))?;
                let Some(destination) = destination else {
                    return Ok(());
                };
                let (_, rep) = self.place_slot(destination)?;
                let destination_ty = self.place_type(destination)?;
                let payload_ty = match resolve(self.state.input.types, destination_ty.semantic_id())
                {
                    Type::Option(inner) => MirType::semantic(*inner),
                    _ => destination_ty,
                };
                // The bridge always returns a binary64 box; do not reinterpret it as
                // integer bits even when the source tensor has integer elements.
                if rep_of(self.state.input.types, payload_ty)? != Rep::Float {
                    return Err(crate::lower::decline_not_yet!(
                        "non_floating_tensor_extremum_result",
                        "non-floating tensor extremum result"
                    ));
                }
                let result = self.coerce(result, Rep::Opt, rep)?;
                let result = if rep == Rep::Float {
                    self.round_float_cell(result, self.place_type(destination)?)?
                } else {
                    result
                };
                self.define_result(destination, Some(result), rep)
            }
            (MirCollectionOp::Sum, Rep::Tensor) => {
                let element = self.tensor_element_type(receiver)?;
                let element_ty = MirType::semantic(element);
                let rep = rep_of(self.state.input.types, element_ty)?;
                // A decimal sum runs exact past the i64 carrier on the interpreter;
                // the bridge's i64 sum would wrap, so it stays declined by name.
                if Self::element_is_decimal(self.state.input.types, element) {
                    return Err(crate::lower::decline_not_yet!(
                        "decimal_tensor_sum",
                        "decimal tensor sum"
                    ));
                }
                let kind = tensor_kind_code(self.state.input.types, element).ok_or_else(|| {
                    crate::lower::decline_not_yet!("tensor_sum_element", "tensor sum element")
                })?;
                let kind = self.builder.ins().iconst(types::I64, kind);
                let bits = self
                    .call_runtime(&abi::device::TENSOR_SUM, &[handle, kind])?
                    .expect("tensor sum returns scalar bits");
                let value = self.element_value(bits, rep);
                self.finish_collection(destination, (Some(value), rep))
            }
            (
                MirCollectionOp::Absolute
                | MirCollectionOp::Signum
                | MirCollectionOp::Minimum
                | MirCollectionOp::Maximum,
                Rep::Dec,
            ) => self.collection_decimal(destination, op, args, handle),
            (
                MirCollectionOp::Floor
                | MirCollectionOp::Ceiling
                | MirCollectionOp::Round
                | MirCollectionOp::Truncate,
                Rep::Float,
            ) => self.collection_floor_scalar(destination, op, handle),
            (MirCollectionOp::Absolute, Rep::Int) => {
                self.collection_absolute_int(destination, handle)
            }
            (MirCollectionOp::Absolute, Rep::Inf) => {
                self.collection_absolute_inf(destination, handle)
            }
            (MirCollectionOp::Absolute, Rep::Float) => {
                self.collection_absolute_float(destination, handle)
            }
            (MirCollectionOp::Signum, Rep::Int) => self.collection_signum_int(destination, handle),
            (MirCollectionOp::Signum, Rep::Inf) => self.collection_sign_inf(destination, handle),
            (
                MirCollectionOp::Minimum | MirCollectionOp::Maximum,
                Rep::Int | Rep::Float | Rep::Inf,
            ) => self.collection_minimum_scalar(destination, op, args, handle, rep),
            (MirCollectionOp::Compare, Rep::Int | Rep::Float | Rep::Text) => {
                self.collection_compare_scalar(destination, args, handle, rep)
            }
            (MirCollectionOp::Signum, Rep::Float) => {
                self.collection_signum_float(destination, handle)
            }
            (MirCollectionOp::ScalarMath(function), Rep::Float | Rep::Int) => {
                self.collection_scalar_math(destination, handle, rep, function)
            }
            (MirCollectionOp::Approximate, Rep::Float | Rep::Int | Rep::Dec | Rep::Inf) => {
                self.collection_approximate_scalar(destination, args)
            }
            (MirCollectionOp::Atan2, Rep::Float) => {
                self.collection_atan2_scalar(destination, args, handle)
            }
            (MirCollectionOp::Hypot, Rep::Float) => {
                self.collection_hypot_scalar(destination, args, handle)
            }
            (MirCollectionOp::Ldexp, Rep::Float) => {
                self.collection_ldexp_scalar(destination, args, handle)
            }
            _ => self.collection_pattern(destination, op, args, receiver, handle, rep),
        }
    }

    /// The two-operand `hypot(y, x)` through the `__faber_clif_v1_float_hypot`
    /// runtime symbol, computed in f64 and narrowed like `atan2`.
    pub(super) fn collection_hypot_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        y: Value,
    ) -> Lowered<()> {
        let result = {
            let Some(destination) = destination else {
                return Err(Decline::new("hypot without destination"));
            };
            let [_, x] = args else {
                return Err(Decline::new("hypot arity"));
            };
            let (x, x_rep) = self.scalar(x)?;
            if x_rep != Rep::Float {
                return Err(Decline::new("hypot operand representation"));
            }
            let computed = self
                .call_runtime(&abi::FLOAT_HYPOT, &[y, x])?
                .ok_or_else(|| Decline::new("hypot result"))?;
            let rounded = if self.float_narrow_place(destination) == 1 {
                let narrow = self.builder.ins().fdemote(types::F32, computed);
                self.builder.ins().fpromote(types::F64, narrow)
            } else {
                computed
            };
            (Some(rounded), Rep::Float)
        };

        self.finish_collection(destination, result)
    }

    /// Single-rounded `x.ldexp(k)` in the destination float format via
    /// `__faber_clif_v1_float_ldexp`, preserving unsigned 64-bit exponents without wrapping.
    pub(super) fn collection_ldexp_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        x: Value,
    ) -> Lowered<()> {
        let result = {
            let Some(destination) = destination else {
                return Err(Decline::new("ldexp without destination"));
            };
            let [_, k_op] = args else {
                return Err(Decline::new("ldexp arity"));
            };
            let (k_val, k_rep) = self.scalar(k_op)?;
            if k_rep != Rep::Int {
                return Err(Decline::new("ldexp exponent representation"));
            }
            let unsigned_exp = self
                .operand_type(k_op)
                .ok()
                .is_some_and(|ty| is_unsigned_int_type(self.state.input.types, ty.semantic_id()));
            let format = self
                .place_type(destination)
                .ok()
                .map_or(radix_types::FloatFormat::F64, |ty| {
                    float_format_of_type(self.state.input.types, ty.semantic_id())
                });
            let unsigned_flag = self
                .builder
                .ins()
                .iconst(types::I8, i64::from(unsigned_exp));
            let packed_fmt = (i64::from(format.sign_bits()) << 16)
                | (i64::from(format.exp_bits()) << 8)
                | i64::from(format.mant_bits());
            let packed_val = self.builder.ins().iconst(types::I32, packed_fmt);
            let computed = self
                .call_runtime(&abi::FLOAT_LDEXP, &[x, k_val, unsigned_flag, packed_val])?
                .ok_or_else(|| Decline::new("ldexp result"))?;
            (Some(computed), Rep::Float)
        };

        self.finish_collection(destination, result)
    }

    /// Regex/match methods precede interval dispatch.
    pub(super) fn collection_pattern(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (
                MirCollectionOp::RegexMatches
                | MirCollectionOp::RegexFind
                | MirCollectionOp::RegexFindAll
                | MirCollectionOp::RegexSplit,
                Rep::Regex,
            ) => self.collection_query_regex(destination, op, args, handle),
            (MirCollectionOp::RegexReplace | MirCollectionOp::RegexReplaceEach, Rep::Regex) => {
                self.collection_replace_regex(destination, op, args, handle)
            }
            (
                MirCollectionOp::MatchText
                | MirCollectionOp::MatchStart
                | MirCollectionOp::MatchEnd,
                Rep::Match,
            ) => self.collection_query_match(destination, op, handle),
            (MirCollectionOp::MatchGroup | MirCollectionOp::MatchNamed, Rep::Match) => {
                self.collection_select_match(destination, op, args, handle)
            }
            _ => self.collection_interval(destination, op, args, receiver, handle, rep),
        }
    }

    /// Integer/interval methods precede list dispatch.
    pub(super) fn collection_interval(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::IntervalClamp, Rep::Int) => {
                self.collection_clamp_int(destination, args, handle)
            }
            (MirCollectionOp::IntervalClamp, Rep::Tuple) => {
                self.collection_interval_clamp(destination, args, handle)
            }
            (MirCollectionOp::IntervalLength | MirCollectionOp::IntervalContains, Rep::Tuple) => {
                self.collection_query_interval(destination, op, args, handle)
            }
            (MirCollectionOp::IntervalIntersect | MirCollectionOp::IntervalUnion, Rep::Tuple) => {
                self.collection_combine_intervals(destination, op, args, handle)
            }
            (MirCollectionOp::IntervalMaterialize, Rep::Tuple) => {
                self.collection_materialize_interval(destination, handle)
            }
            _ => self.collection_list(destination, op, args, receiver, handle, rep),
        }
    }

    /// List methods precede map/set dispatch.
    pub(super) fn collection_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::List) => {
                self.collection_length_list(destination, handle)
            }
            (MirCollectionOp::Minimum | MirCollectionOp::Maximum, Rep::List) => {
                self.collection_minimum_list(destination, op, args, receiver, handle)
            }
            (MirCollectionOp::Index, Rep::List) => {
                self.collection_index_list(destination, args, handle)
            }
            (MirCollectionOp::Append, Rep::List) => {
                self.collection_append_list(args, receiver, handle)
            }
            (MirCollectionOp::Contains, Rep::List) => {
                self.collection_contains_list(destination, args, receiver, handle)
            }
            (MirCollectionOp::Sum, Rep::List) => {
                self.collection_sum_list(destination, receiver, handle)
            }
            (MirCollectionOp::SortByKeys, Rep::List) => {
                self.collection_sort_list_by_keys(destination, args, handle)
            }
            (MirCollectionOp::AppendImmutable, Rep::List) => {
                self.collection_append_list_copy(destination, args, receiver, handle)
            }
            (
                MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst,
                Rep::List,
            ) => self.collection_take_list(destination, op, args, handle),
            (MirCollectionOp::First | MirCollectionOp::Last, Rep::List) => {
                self.collection_first_list(destination, op, receiver, handle)
            }
            (MirCollectionOp::RemoveFirst | MirCollectionOp::RemoveLast, Rep::List) => {
                self.collection_remove_list_end(destination, op, receiver, handle)
            }
            (MirCollectionOp::ReverseInPlace, Rep::List) => {
                self.collection_reverse_list_in_place(handle)
            }
            (MirCollectionOp::Compare, Rep::Tuple | Rep::List) => {
                self.collection_compare_list(destination, args, handle, rep)
            }
            (MirCollectionOp::ArgMax | MirCollectionOp::ArgMin, Rep::List) => {
                self.collection_arg_extremum_list(destination, op, handle)
            }
            (MirCollectionOp::Reverse, Rep::List) => {
                self.collection_reverse_list(destination, handle)
            }
            (MirCollectionOp::Sort, Rep::List) => self.collection_sort_list(destination, handle),
            _ => self.collection_map(destination, op, args, receiver, handle, rep),
        }
    }

    /// Map/set methods precede text dispatch.
    pub(super) fn collection_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Map | Rep::Set) => {
                self.collection_length_map(destination, handle)
            }
            (MirCollectionOp::IsEmpty, Rep::Map | Rep::Set) => {
                self.collection_is_empty_map(destination, handle)
            }
            (MirCollectionOp::Index, Rep::Map) => {
                self.collection_index_map(destination, args, receiver, handle)
            }
            (MirCollectionOp::Contains | MirCollectionOp::Delete, Rep::Map | Rep::Set) => {
                self.collection_contains_map(destination, op, args, receiver, handle)
            }
            (MirCollectionOp::Put, Rep::Map) => self.collection_put_map(args, receiver, handle),
            (MirCollectionOp::Append, Rep::Set) => {
                self.collection_append_set(args, receiver, handle)
            }
            (MirCollectionOp::Keys, Rep::Map) => self.collection_keys_map(destination, handle),
            (MirCollectionOp::Values, Rep::Map) => self.collection_values_map(destination, handle),
            (
                MirCollectionOp::Union
                | MirCollectionOp::Intersection
                | MirCollectionOp::Difference
                | MirCollectionOp::SymmetricDifference,
                Rep::Set,
            ) => self.collection_set_algebra(destination, op, args, handle),
            (MirCollectionOp::IsSubset | MirCollectionOp::IsSuperset, Rep::Set) => {
                self.collection_set_relation(destination, op, args, handle)
            }
            _ => self.collection_text(destination, op, args, handle, rep),
        }
    }

    /// Text-only methods precede shared sequence dispatch.
    pub(super) fn collection_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::Length, Rep::Text) => {
                self.collection_length_text(destination, handle)
            }
            (MirCollectionOp::TextEscape, Rep::Text) => {
                self.collection_escape_text(destination, handle)
            }
            (MirCollectionOp::Index, Rep::Text) => {
                self.collection_index_text(destination, args, handle)
            }
            (
                MirCollectionOp::Uppercase | MirCollectionOp::Lowercase | MirCollectionOp::Trim,
                Rep::Text,
            ) => self.collection_map_text(destination, op, handle),
            (
                MirCollectionOp::StartsWith | MirCollectionOp::EndsWith | MirCollectionOp::Contains,
                Rep::Text,
            ) => self.collection_test_text(destination, op, args, handle),
            (MirCollectionOp::Split, Rep::Text) => {
                self.collection_split_text(destination, args, handle)
            }
            (MirCollectionOp::Replace, Rep::Text) => {
                self.collection_replace_text(destination, args, handle)
            }
            _ => self.collection_shared(destination, op, args, handle, rep),
        }
    }

    /// Refuse unmatched operation/carrier pairs after shared methods.
    pub(super) fn collection_shared(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        match (op, rep) {
            (MirCollectionOp::IsEmpty, Rep::Text | Rep::List) => {
                self.collection_is_empty_sequence(destination, handle, rep)
            }
            (MirCollectionOp::Slice, Rep::List | Rep::Text) => {
                self.collection_slice_shared(destination, args, handle, rep)
            }
            _ => Err(crate::lower::decline_not_yet!(
                "collection_operation_on",
                format!("collection operation {op:?} on {rep:?}")
            )),
        }
    }

    /// Store only with both destination and value; effects remain otherwise.
    pub(super) fn finish_collection(
        &mut self,
        destination: Option<&MirPlace>,
        result: (Option<Value>, Rep),
    ) -> Lowered<()> {
        match (destination, result.0) {
            (Some(destination), value @ Some(_)) => {
                self.define_result(destination, value, result.1)
            }
            _ => Ok(()),
        }
    }

    /// Text length is not the header's byte length.
    pub(super) fn collection_length_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::TEXT_LEN, &[handle])?, Rep::Int) };

        self.finish_collection(destination, result)
    }

    /// Read runtime length even for a discarded result.
    pub(super) fn collection_length_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::LIST_LEN, &[handle])?, Rep::Int) };

        self.finish_collection(destination, result)
    }

    /// Text/list emptiness uses the corresponding length ABI.
    pub(super) fn collection_is_empty_sequence(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let symbol = if rep == Rep::Text {
                &abi::TEXT_LEN
            } else {
                &abi::LIST_LEN
            };
            let length = self
                .call_runtime(symbol, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            (
                Some(self.builder.ins().icmp(IntCC::Equal, length, zero)),
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Rounded floats use trapping conversion to `i64`.
    pub(super) fn collection_floor_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let rounded = match op {
                MirCollectionOp::Floor => self.builder.ins().floor(handle),
                MirCollectionOp::Ceiling => self.builder.ins().ceil(handle),
                MirCollectionOp::Round => self.builder.ins().nearest(handle),
                _ => self.builder.ins().trunc(handle),
            };
            (
                Some(self.builder.ins().fcvt_to_sint(types::I64, rounded)),
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Select unchecked negation for a negative integer.
    pub(super) fn collection_absolute_int(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let negative = self.builder.ins().icmp(IntCC::SignedLessThan, handle, zero);
            let flipped = self.builder.ins().ineg(handle);
            (
                Some(self.builder.ins().select(negative, flipped, handle)),
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Clear the sign without integer conversion.
    pub(super) fn collection_absolute_float(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (Some(self.builder.ins().fabs(handle)), Rep::Float) };

        self.finish_collection(destination, result)
    }

    /// Negate a negative unbounded integer, leaving a nonnegative one as it is.
    pub(super) fn collection_absolute_inf(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let negative = self
                .call_runtime(&abi::INF_NEGATIVE, &[handle])?
                .ok_or_else(|| Decline::new("inf sign result"))?;
            let zero = self.builder.ins().iconst(types::I8, 0);
            let is_negative = self.builder.ins().icmp(IntCC::NotEqual, negative, zero);
            let flipped = self
                .call_runtime(&abi::INF_NEG, &[handle])?
                .ok_or_else(|| Decline::new("inf negation result"))?;
            (
                Some(self.builder.ins().select(is_negative, flipped, handle)),
                Rep::Inf,
            )
        };

        self.finish_collection(destination, result)
    }

    /// The runtime's three-way inf order is already -1, 0 or 1.
    pub(super) fn collection_sign_inf(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let zero = self
                .call_runtime(&abi::INF_INT, &[zero])?
                .ok_or_else(|| Decline::new("inf zero result"))?;
            let order = self
                .call_runtime(&abi::INF_COMPARE, &[handle, zero])?
                .ok_or_else(|| Decline::new("inf sign result"))?;
            let order = self.builder.ins().sextend(types::I64, order);
            let sign = self
                .call_runtime(&abi::INF_INT, &[order])?
                .ok_or_else(|| Decline::new("inf signum result"))?;
            (Some(sign), Rep::Inf)
        };

        self.finish_collection(destination, result)
    }

    /// Signed comparison flags produce -1/0/1.
    pub(super) fn collection_signum_int(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let positive = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThan, handle, zero);
            let negative = self.builder.ins().icmp(IntCC::SignedLessThan, handle, zero);
            let positive = self.builder.ins().uextend(types::I64, positive);
            let negative = self.builder.ins().uextend(types::I64, negative);
            (Some(self.builder.ins().isub(positive, negative)), Rep::Int)
        };

        self.finish_collection(destination, result)
    }

    /// Require matching carriers for integer/float min/max.
    pub(super) fn collection_minimum_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("minimum arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != rep {
                return Err(Decline::new("minimum operand representation"));
            }
            let smallest = op == MirCollectionOp::Minimum;
            let picked = match (rep, smallest) {
                // The unbounded runtime's three-way order selects the exact operand.
                (Rep::Inf, _) => {
                    let order = self
                        .call_runtime(&abi::INF_COMPARE, &[handle, other])?
                        .ok_or_else(|| Decline::new("inf order result"))?;
                    let zero = self.builder.ins().iconst(types::I32, 0);
                    let cc = if smallest {
                        IntCC::SignedGreaterThan
                    } else {
                        IntCC::SignedLessThan
                    };
                    let take_other = self.builder.ins().icmp(cc, order, zero);
                    self.builder.ins().select(take_other, other, handle)
                }
                // No `smin`/`smax` on `I128` in Cranelift's x86-64 backend.
                (Rep::Int, _) if self.is_wide(handle) => {
                    let cc = if smallest {
                        IntCC::SignedGreaterThan
                    } else {
                        IntCC::SignedLessThan
                    };
                    self.wide_pick(cc, handle, other)
                }
                (Rep::Int, true) => self.builder.ins().smin(handle, other),
                (Rep::Int, false) => self.builder.ins().smax(handle, other),
                (_, true) => self.builder.ins().fmin(handle, other),
                (_, false) => self.builder.ins().fmax(handle, other),
            };
            (Some(picked), rep)
        };

        self.finish_collection(destination, result)
    }

    /// `y.atan2(x)` through the runtime's libm call, rounded like scalar math.
    pub(super) fn collection_atan2_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        y: Value,
    ) -> Lowered<()> {
        let result = {
            let Some(destination) = destination else {
                return Err(Decline::new("atan2 without destination"));
            };
            let [_, x] = args else {
                return Err(Decline::new("atan2 arity"));
            };
            let (x, x_rep) = self.scalar(x)?;
            if x_rep != Rep::Float {
                return Err(Decline::new("atan2 operand representation"));
            }
            let computed = self
                .call_runtime(&abi::FLOAT_ATAN2, &[y, x])?
                .ok_or_else(|| Decline::new("atan2 result"))?;
            let rounded = if self.float_narrow_place(destination) == 1 {
                let narrow = self.builder.ins().fdemote(types::F32, computed);
                self.builder.ins().fpromote(types::F64, narrow)
            } else {
                computed
            };
            (Some(rounded), Rep::Float)
        };

        self.finish_collection(destination, result)
    }

    /// Numeric modes apply min/max bounds elementwise.
    pub(super) fn collection_minimum_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, bound] = args else {
                return Err(Decline::new("list extremum arity"));
            };
            let element = self.element_type(self.operand_type(receiver)?)?;
            let element_rep = rep_of(self.state.input.types, element)?;
            let (bound, bound_rep) = self.scalar(bound)?;
            if bound_rep != element_rep {
                return Err(Decline::new("list extremum bound representation"));
            }
            let mode = match (element_rep, op == MirCollectionOp::Minimum) {
                (Rep::Int, true) => 0,
                (Rep::Int, false) => 1,
                (Rep::Float, true) => 2,
                (Rep::Float, false) => 3,
                _ => return Err(Decline::new("list extremum over a non-number list")),
            };
            let bound = self.element_bits(bound, element_rep);
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::LIST_EXTREMUM, &[handle, bound, mode])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Delegate escaping to the text runtime.
    pub(super) fn collection_escape_text(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::TEXT_ESCAPE, &[handle])?, Rep::Text) };

        self.finish_collection(destination, result)
    }

    /// Query kind selects bool/optional/list; require text input.
    pub(super) fn collection_query_regex(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, text] = args else {
                return Err(Decline::new("regex operation arity"));
            };
            let (text, text_rep) = self.scalar(text)?;
            if !matches!(text_rep, Rep::Text | Rep::Char) {
                return Err(Decline::new("regex operation on a non-text"));
            }
            let (symbol, result) = match op {
                MirCollectionOp::RegexMatches => (&abi::REGEX_MATCHES, Rep::Bool),
                MirCollectionOp::RegexFind => (&abi::REGEX_FIND, Rep::Opt),
                MirCollectionOp::RegexFindAll => (&abi::REGEX_FIND_ALL, Rep::List),
                _ => (&abi::REGEX_SPLIT, Rep::List),
            };
            (self.call_runtime(symbol, &[handle, text])?, result)
        };

        self.finish_collection(destination, result)
    }

    /// Operation selects text or replacement-list input.
    pub(super) fn collection_replace_regex(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, text, replacement] = args else {
                return Err(Decline::new("regex replace arity"));
            };
            let (text, text_rep) = self.scalar(text)?;
            let (replacement, replacement_rep) = self.scalar(replacement)?;
            let wanted = if op == MirCollectionOp::RegexReplace {
                Rep::Text
            } else {
                Rep::List
            };
            if !matches!(text_rep, Rep::Text | Rep::Char)
                || (replacement_rep != wanted
                    && !(wanted == Rep::Text && replacement_rep == Rep::Char))
            {
                return Err(Decline::new("regex replace operands"));
            }
            let symbol = if op == MirCollectionOp::RegexReplace {
                &abi::REGEX_REPLACE
            } else {
                &abi::REGEX_REPLACE_EACH
            };
            (
                self.call_runtime(symbol, &[handle, text, replacement])?,
                Rep::Text,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Read stored match text or bounds.
    pub(super) fn collection_query_match(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let (symbol, result) = match op {
                MirCollectionOp::MatchText => (&abi::MATCH_TEXT, Rep::Text),
                MirCollectionOp::MatchStart => (&abi::MATCH_START, Rep::Int),
                _ => (&abi::MATCH_END, Rep::Int),
            };
            (self.call_runtime(symbol, &[handle])?, result)
        };

        self.finish_collection(destination, result)
    }

    /// Number/name selection returns optional groups.
    pub(super) fn collection_select_match(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, selector] = args else {
                return Err(Decline::new("match group arity"));
            };
            let (selector, selector_rep) = self.scalar(selector)?;
            let symbol = match (op, selector_rep) {
                (MirCollectionOp::MatchGroup, Rep::Int) => &abi::MATCH_GROUP,
                (MirCollectionOp::MatchNamed, Rep::Text | Rep::Char) => &abi::MATCH_NAMED,
                _ => {
                    return Err(crate::lower::decline_not_yet!(
                        "match_group_selector",
                        "match group selector"
                    ));
                }
            };
            (self.call_runtime(symbol, &[handle, selector])?, Rep::Opt)
        };

        self.finish_collection(destination, result)
    }

    /// Optional destinations select non-trapping lookup.
    pub(super) fn collection_index_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, index] = args else {
                return Err(Decline::new("index arity"));
            };
            let (index_val, index_rep) = self.scalar(index)?;
            if index_rep != Rep::Int {
                return Err(Decline::new("text index representation"));
            }
            let index = self.integer_index_for_operand(index, index_val, index_rep)?;
            let optional = match destination {
                Some(destination) => {
                    let ty = self.place_type(destination)?;
                    rep_of(self.state.input.types, ty)? == Rep::Opt
                }
                None => false,
            };
            if optional {
                let found = self
                    .call_runtime(&abi::TEXT_INDEX_OPT, &[handle, index])?
                    .ok_or_else(|| Decline::new("text index result"))?;
                (Some(found), Rep::Opt)
            } else {
                let character = self
                    .call_runtime(&abi::TEXT_INDEX, &[handle, index])?
                    .ok_or_else(|| Decline::new("text index result"))?;
                (Some(character), Rep::Text)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Integer clamp uses interval query mode.
    pub(super) fn collection_clamp_int(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, target] = args else {
                return Err(Decline::new("interval clamp arity"));
            };
            let (target, target_rep) = self.scalar(target)?;
            if target_rep != Rep::Tuple {
                return Err(Decline::new("interval clamp representation"));
            }
            let mode = self.builder.ins().iconst(types::I32, 2);
            (
                self.call_runtime(&abi::INTERVAL_QUERY, &[mode, target, handle])?,
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Empty intersection traps rather than returning none.
    pub(super) fn collection_interval_clamp(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("interval clamp arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Tuple {
                return Err(Decline::new("interval clamp representation"));
            }
            let mode = self.builder.ins().iconst(types::I32, 2);
            let boxed = self
                .call_runtime(&abi::INTERVAL_COMBINE, &[mode, handle, other])?
                .ok_or_else(|| Decline::new("interval clamp result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let empty = self.builder.ins().icmp(IntCC::Equal, boxed, zero);
            self.trap_if(empty, trap_text::INTERVAL_CLAMP_EMPTY)?;
            (self.call_runtime(&abi::OPT_BITS, &[boxed])?, Rep::Tuple)
        };

        self.finish_collection(destination, result)
    }

    /// Normalize runtime containment results to `i8` booleans.
    pub(super) fn collection_query_interval(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let (mode, value) = if op == MirCollectionOp::IntervalLength {
                (0, self.builder.ins().iconst(types::I64, 0))
            } else {
                let [_, value] = args else {
                    return Err(Decline::new("interval query arity"));
                };
                let (value, value_rep) = self.scalar(value)?;
                if value_rep != Rep::Int {
                    return Err(Decline::new("interval query representation"));
                }
                (
                    if op == MirCollectionOp::IntervalContains {
                        1
                    } else {
                        2
                    },
                    value,
                )
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            let answer = self
                .call_runtime(&abi::INTERVAL_QUERY, &[mode, handle, value])?
                .ok_or_else(|| Decline::new("interval query result"))?;
            if op == MirCollectionOp::IntervalContains {
                let zero = self.builder.ins().iconst(types::I64, 0);
                (
                    Some(self.builder.ins().icmp(IntCC::NotEqual, answer, zero)),
                    Rep::Bool,
                )
            } else {
                (Some(answer), Rep::Int)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Return optional intersection/union handles.
    pub(super) fn collection_combine_intervals(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("interval combine arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Tuple {
                return Err(Decline::new("interval combine representation"));
            }
            let mode = self
                .builder
                .ins()
                .iconst(types::I32, i64::from(op == MirCollectionOp::IntervalUnion));
            (
                self.call_runtime(&abi::INTERVAL_COMBINE, &[mode, handle, other])?,
                Rep::Opt,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Require a list destination if present.
    pub(super) fn collection_materialize_interval(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            if let Some(destination) = destination {
                let ty = self.place_type(destination)?;
                match resolve(self.state.input.types, ty.semantic_id()) {
                    Type::Tensor(element, _) => {
                        if self.state.input.device.is_none() {
                            return Err(crate::lower::decline_not_yet!(
                                "interval_materialized_as_a_non_list",
                                "interval materialized as a non-list"
                            ));
                        }
                        let list = self
                            .call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?
                            .ok_or_else(|| Decline::new("interval materialize list result"))?;
                        let extents =
                            self.tensor_extents(ty, None, "interval materialize tensor")?;
                        let kind = self.flat_kind(*element, "interval materialize tensor")?;
                        let kind = self.builder.ins().iconst(types::I64, kind);
                        let zero_tag = self.builder.ins().iconst(types::I32, 0);
                        let zero_bits = self.builder.ins().iconst(types::I64, 0);
                        let exact = self.builder.ins().iconst(types::I32, 0);
                        let tensor = self
                            .call_runtime(
                                &abi::device::TENSOR_FROM_FLAT,
                                &[list, extents, kind, zero_tag, zero_bits, exact],
                            )?
                            .ok_or_else(|| Decline::new("interval materialize tensor result"))?;
                        let zero = self.builder.ins().iconst(types::I64, 0);
                        let failed = self.builder.ins().icmp(IntCC::Equal, tensor, zero);
                        let tensor = self.finish_conversion(
                            tensor,
                            Some((
                                failed,
                                convert::Failure::Call(&abi::device::TENSOR_FLAT_FAILURE),
                            )),
                            None,
                            Rep::Tensor,
                            None,
                        )?;
                        (Some(tensor), Rep::Tensor)
                    }
                    _ if rep_of(self.state.input.types, ty)? != Rep::List => {
                        return Err(crate::lower::decline_not_yet!(
                            "interval_materialized_as_a_non_list",
                            "interval materialized as a non-list"
                        ));
                    }
                    _ => (
                        self.call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?,
                        Rep::List,
                    ),
                }
            } else {
                (
                    self.call_runtime(&abi::INTERVAL_MATERIALIZE, &[handle])?,
                    Rep::List,
                )
            }
        };

        self.finish_collection(destination, result)
    }

    /// Windows return lists; scalar indices need a destination for decoding.
    pub(super) fn collection_index_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, index] = args else {
                return Err(Decline::new("index arity"));
            };
            let (index_val, index_rep) = self.scalar(index)?;
            if index_rep == Rep::Tuple {
                let window = self
                    .call_runtime(&abi::LIST_RANGE, &[handle, index_val])?
                    .ok_or_else(|| Decline::new("list window result"))?;
                let Some(destination) = destination else {
                    return Ok(());
                };
                return self.define_result(destination, Some(window), Rep::List);
            }
            let index = self.integer_index_for_operand(index, index_val, index_rep)?;
            let Some(destination) = destination else {
                return Err(Decline::new("index without destination"));
            };
            let element = self.place_type(destination)?;
            let element_rep = rep_of(self.state.input.types, element)?;
            let list_element = self.element_type(self.operand_type(&args[0])?)?;
            if element_rep == Rep::Opt && rep_of(self.state.input.types, list_element)? != Rep::Opt
            {
                let found = self
                    .call_runtime(&abi::LIST_GET_OPT, &[handle, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                (Some(found), Rep::Opt)
            } else {
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[handle, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                (Some(self.element_value(bits, element_rep)), element_rep)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Guard literal capacity before any append-like operation; computed capacities decline.
    fn guard_bounded_append(&mut self, receiver: &MirOperand, handle: Value) -> Lowered<()> {
        if let Type::BoundedArray { capacity, .. }
        | Type::BoundedQueue { capacity, .. }
        | Type::BoundedStack { capacity, .. }
        | Type::BoundedOcteti { capacity } = resolve(
            self.state.input.types,
            self.operand_type(receiver)?.semantic_id(),
        ) {
            let radix_types::IndexExpr::Literal(bound) =
                self.state.input.types.get_index(*capacity)
            else {
                return Err(crate::lower::decline_not_yet!(
                    "append_to_a_list_of_computed_capacity",
                    "append to a list of computed capacity"
                ));
            };
            let bound = i64::try_from(*bound).map_err(|_| Decline::new("bounded list capacity"))?;
            let live = self
                .call_runtime(&abi::LIST_LEN, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let limit = self.builder.ins().iconst(types::I64, bound);
            let full = self
                .builder
                .ins()
                .icmp(IntCC::SignedGreaterThanOrEqual, live, limit);
            self.trap_if(full, trap_text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY)?;
        }
        Ok(())
    }

    /// Guard literal capacity before mutation; computed capacities decline.
    pub(super) fn collection_append_list(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        self.guard_bounded_append(receiver, handle)?;
        let element = self.element_type(self.operand_type(receiver)?)?;
        let (value, item_rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(item_rep, element)?;
        let bits = self.element_bits(value, item_rep);
        self.call_runtime(&abi::LIST_PUSH, &[handle, tag, bits])?;
        Ok(())
    }

    /// Use declared element width for the search tag.
    pub(super) fn collection_contains_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, item] = args else {
                return Err(Decline::new("contains arity"));
            };
            let element = self.element_type(self.operand_type(receiver)?)?;
            let (value, item_rep) = self.element_operand(item, element)?;
            let tag = self.cell_tag_value(item_rep, element)?;
            let bits = self.element_bits(value, item_rep);
            (
                self.call_runtime(&abi::LIST_CONTAINS, &[handle, tag, bits])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Use the common map/set entry count ABI.
    pub(super) fn collection_length_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::MAP_LEN, &[handle])?, Rep::Int) };

        self.finish_collection(destination, result)
    }

    /// Map/set emptiness shares the count ABI.
    pub(super) fn collection_is_empty_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let length = self
                .call_runtime(&abi::MAP_LEN, &[handle])?
                .ok_or_else(|| Decline::new("length result"))?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            (
                Some(self.builder.ins().icmp(IntCC::Equal, length, zero)),
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Destination optionality selects lookup ABI.
    pub(super) fn collection_index_map(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, key] = args else {
                return Err(Decline::new("index arity"));
            };
            let Some(destination) = destination else {
                return Err(Decline::new("index without destination"));
            };
            let (key_ty, value_ty) = self.map_types(self.operand_type(receiver)?)?;
            let (key, key_rep) = self.element_operand(key, key_ty)?;
            let key_tag = self.cell_tag_value(key_rep, key_ty)?;
            let key = self.element_bits(key, key_rep);
            let result_rep = rep_of(self.state.input.types, self.place_type(destination)?)?;
            let open_values = matches!(
                resolve(self.state.input.types, value_ty.semantic_id()),
                Type::Primitive(Primitive::Valor | Primitive::Json)
            );
            if result_rep == Rep::Opt {
                // An open-data map hands its stored box back; any other optional wraps the entry.
                let symbol = if open_values {
                    &abi::MAP_GET_OPEN
                } else {
                    &abi::MAP_GET_OPT
                };
                (
                    self.call_runtime(symbol, &[handle, key_tag, key])?,
                    Rep::Opt,
                )
            } else {
                let bits = self
                    .call_runtime(&abi::MAP_GET, &[handle, key_tag, key])?
                    .ok_or_else(|| Decline::new("map get result"))?;
                (Some(self.element_value(bits, result_rep)), result_rep)
            }
        };

        self.finish_collection(destination, result)
    }

    /// Membership/deletion share tagged keys and boolean results.
    pub(super) fn collection_contains_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, key] = args else {
                return Err(Decline::new("key arity"));
            };
            let key_ty = match resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ) {
                Type::Map(key, _) | Type::Ledger(key, _) | Type::Set(key) => {
                    MirType::semantic(*key)
                }
                _ => return Err(Decline::new("key access of a non-map")),
            };
            let (key, key_rep) = self.element_operand(key, key_ty)?;
            let key_tag = self.cell_tag_value(key_rep, key_ty)?;
            let key = self.element_bits(key, key_rep);
            let symbol = if op == MirCollectionOp::Delete {
                &abi::MAP_REMOVE
            } else {
                &abi::MAP_HAS
            };
            (
                self.call_runtime(symbol, &[handle, key_tag, key])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Coerce/tag keys and values independently.
    pub(super) fn collection_put_map(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, key, value] = args else {
            return Err(Decline::new("put arity"));
        };
        let (key_ty, value_ty) = self.map_types(self.operand_type(receiver)?)?;
        let (key, key_rep) = self.element_operand(key, key_ty)?;
        let (value, value_rep) = self.element_operand(value, value_ty)?;
        let key_tag = self.cell_tag_value(key_rep, key_ty)?;
        let key = self.element_bits(key, key_rep);
        let value_tag = self.cell_tag_value(value_rep, value_ty)?;
        let value = self.element_bits(value, value_rep);
        self.call_runtime(&abi::MAP_SET, &[handle, key_tag, key, value_tag, value])?;
        Ok(())
    }

    /// Store a tagged key with unused zero value.
    pub(super) fn collection_append_set(
        &mut self,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let [_, item] = args else {
            return Err(Decline::new("append arity"));
        };
        let element = match resolve(
            self.state.input.types,
            self.operand_type(receiver)?.semantic_id(),
        ) {
            Type::Set(element) => MirType::semantic(*element),
            _ => return Err(crate::lower::decline_not_yet!("set_type", "set type")),
        };
        let (value, rep) = self.element_operand(item, element)?;
        let tag = self.cell_tag_value(rep, element)?;
        let bits = self.element_bits(value, rep);
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero = self.builder.ins().iconst(types::I64, 0);
        self.call_runtime(&abi::MAP_SET, &[handle, tag, bits, zero_tag, zero])?;
        Ok(())
    }

    /// Return keys retaining stored tags.
    pub(super) fn collection_keys_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::MAP_KEYS, &[handle])?, Rep::List) };

        self.finish_collection(destination, result)
    }

    /// Return values retaining stored tags.
    pub(super) fn collection_values_map(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::MAP_VALUES, &[handle])?, Rep::List) };

        self.finish_collection(destination, result)
    }

    /// Case/trim operations use runtime modes.
    pub(super) fn collection_map_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let mode = match op {
                MirCollectionOp::Uppercase => 0,
                MirCollectionOp::Lowercase => 1,
                _ => 2,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::TEXT_MAP, &[handle, mode])?,
                Rep::Text,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Prefix/suffix/containment require a text needle.
    pub(super) fn collection_test_text(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("text test arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Text {
                return Err(Decline::new("text test operand"));
            }
            let mode = match op {
                MirCollectionOp::StartsWith => 0,
                MirCollectionOp::EndsWith => 1,
                _ => 2,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::TEXT_TEST, &[handle, other, mode])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Require a text delimiter; return a list.
    pub(super) fn collection_split_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, delimiter] = args else {
                return Err(Decline::new("split arity"));
            };
            let (delimiter, delimiter_rep) = self.scalar(delimiter)?;
            if delimiter_rep != Rep::Text {
                return Err(crate::lower::decline_not_yet!(
                    "split_delimiter",
                    "split delimiter"
                ));
            }
            (
                self.call_runtime(&abi::TEXT_SPLIT, &[handle, delimiter])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Require text search/replacement operands.
    pub(super) fn collection_replace_text(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, from, to] = args else {
                return Err(Decline::new("replace arity"));
            };
            let (from, from_rep) = self.scalar(from)?;
            let (to, to_rep) = self.scalar(to)?;
            if from_rep != Rep::Text || to_rep != Rep::Text {
                return Err(Decline::new("replace operands"));
            }
            (
                self.call_runtime(&abi::TEXT_REPLACE, &[handle, from, to])?,
                Rep::Text,
            )
        };

        self.finish_collection(destination, result)
    }

    pub(super) fn collection_sum_list(
        &mut self,
        destination: Option<&MirPlace>,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let element = self.element_type(self.operand_type(receiver)?)?;
            match rep_of(self.state.input.types, element)? {
                Rep::Int
                    if matches!(
                        resolve(self.state.input.types, element.semantic_id()),
                        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
                    ) =>
                {
                    let total = self.call_runtime(&abi::LIST_SUM_U64, &[handle])?;
                    let wide = destination.is_some_and(|destination| {
                        self.wide_slots.contains(&Self::base_slot(destination))
                    });
                    let total = total.map(|bits| {
                        if wide {
                            self.builder.ins().uextend(types::I128, bits)
                        } else {
                            bits
                        }
                    });
                    (total, Rep::Int)
                }
                Rep::Int
                    if destination
                        .is_some_and(|place| self.wide_slots.contains(&Self::base_slot(place))) =>
                {
                    let unsigned = matches!(
                        resolve(self.state.input.types, element.semantic_id()),
                        Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64)
                            | Type::ModularWord(NumericWidth::U64)
                            | Type::SaturatingWord(NumericWidth::U64)
                    );
                    let mode = self.builder.ins().iconst(types::I32, i64::from(unsigned));
                    let sum = self.runtime_wide(&abi::LIST_SUM_WIDE, &[handle, mode])?;
                    (Some(sum), Rep::Int)
                }
                Rep::Int => (self.call_runtime(&abi::LIST_SUM_I64, &[handle])?, Rep::Int),
                Rep::Float => (
                    self.call_runtime(&abi::LIST_SUM_F64, &[handle])?,
                    Rep::Float,
                ),
                Rep::Dec => (self.call_runtime(&abi::LIST_SUM_DEC, &[handle])?, Rep::Dec),
                Rep::Inf => (self.call_runtime(&abi::LIST_SUM_INF, &[handle])?, Rep::Inf),
                _ => return Err(Decline::new("sum of a non-number list")),
            }
        };
        self.finish_collection(destination, result)
    }

    /// Same-carrier -1/0/1 ordering; unordered floats give zero.
    pub(super) fn collection_compare_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("compare arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != rep {
                return Err(Decline::new("compare operand representation"));
            }
            let ordering = match rep {
                Rep::Text => self
                    .call_runtime(&abi::TEXT_CMP, &[handle, other])?
                    .ok_or_else(|| Decline::new("compare result"))?,
                Rep::Int => {
                    let less = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedLessThan, handle, other);
                    let more = self
                        .builder
                        .ins()
                        .icmp(IntCC::SignedGreaterThan, handle, other);
                    let less = self.builder.ins().uextend(types::I64, less);
                    let more = self.builder.ins().uextend(types::I64, more);
                    self.builder.ins().isub(more, less)
                }
                _ => {
                    let less = self.builder.ins().fcmp(FloatCC::LessThan, handle, other);
                    let more = self.builder.ins().fcmp(FloatCC::GreaterThan, handle, other);
                    let less = self.builder.ins().uextend(types::I64, less);
                    let more = self.builder.ins().uextend(types::I64, more);
                    self.builder.ins().isub(more, less)
                }
            };
            (Some(ordering), Rep::Int)
        };

        self.finish_collection(destination, result)
    }

    /// Paired ordering requires list keys.
    pub(super) fn collection_sort_list_by_keys(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, keys] = args else {
                return Err(Decline::new("sort by keys arity"));
            };
            let (keys, keys_rep) = self.scalar(keys)?;
            if keys_rep != Rep::List {
                return Err(Decline::new("sort keys representation"));
            }
            (
                self.call_runtime(&abi::LIST_SORTED_BY_KEYS, &[handle, keys])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Coerce/tag an item for copy-on-append.
    pub(super) fn collection_append_list_copy(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, item] = args else {
                return Err(Decline::new("append arity"));
            };
            self.guard_bounded_append(receiver, handle)?;
            let element = self.element_type(self.operand_type(receiver)?)?;
            let (value, item_rep) = self.element_operand(item, element)?;
            let tag = self.cell_tag_value(item_rep, element)?;
            let bits = self.element_bits(value, item_rep);
            (
                self.call_runtime(&abi::LIST_APPENDED, &[handle, tag, bits])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Text/list slicing requires integer half-open bounds.
    pub(super) fn collection_slice_shared(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, start, end] = args else {
                return Err(Decline::new("slice arity"));
            };
            let (start, start_rep) = self.scalar(start)?;
            let (end, end_rep) = self.scalar(end)?;
            if start_rep != Rep::Int || end_rep != Rep::Int {
                return Err(Decline::new("slice bound representation"));
            }
            let symbol = if rep == Rep::Text {
                &abi::TEXT_SLICE
            } else {
                &abi::LIST_SLICE
            };
            (self.call_runtime(symbol, &[handle, start, end])?, rep)
        };

        self.finish_collection(destination, result)
    }

    /// Integer count plus mode selects take/drop window.
    pub(super) fn collection_take_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, count] = args else {
                return Err(Decline::new("window arity"));
            };
            let (count, count_rep) = self.scalar(count)?;
            if count_rep != Rep::Int {
                return Err(Decline::new("window count representation"));
            }
            let mode = match op {
                MirCollectionOp::Take => 0,
                MirCollectionOp::TakeLast => 1,
                _ => 2,
            };
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::LIST_WINDOW, &[handle, mode, count])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Optional endpoint lookup makes empty lists yield none.
    pub(super) fn collection_first_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let nonempty = matches!(
            resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ),
            Type::RangedArray { min, .. } if *min > 0
        );
        let result = {
            let index = if op == MirCollectionOp::First {
                self.builder.ins().iconst(types::I64, 0)
            } else {
                let length = self
                    .call_runtime(&abi::LIST_LEN, &[handle])?
                    .ok_or_else(|| Decline::new("length result"))?;
                let one = self.builder.ins().iconst(types::I64, 1);
                self.builder.ins().isub(length, one)
            };
            if nonempty {
                let element = self.element_type(self.operand_type(receiver)?)?;
                let rep = rep_of(self.state.input.types, element)?;
                let bits = self
                    .call_runtime(&abi::LIST_GET, &[handle, index])?
                    .ok_or_else(|| Decline::new("list get result"))?;
                (Some(self.element_value(bits, rep)), rep)
            } else {
                (
                    self.call_runtime(&abi::LIST_GET_OPT, &[handle, index])?,
                    Rep::Opt,
                )
            }
        };

        self.finish_collection(destination, result)
    }

    /// A ranged minimum above zero makes each successful endpoint removal nonempty; the helper
    /// that calls this intrinsic has already rejected a removal at the minimum.
    pub(super) fn collection_remove_list_end(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        receiver: &MirOperand,
        handle: Value,
    ) -> Lowered<()> {
        let nonempty_after = matches!(
            resolve(
                self.state.input.types,
                self.operand_type(receiver)?.semantic_id(),
            ),
            Type::RangedArray { min, .. } if *min > 0
        );
        let result = if nonempty_after {
            let element = self.element_type(self.operand_type(receiver)?)?;
            let rep = rep_of(self.state.input.types, element)?;
            let index = if op == MirCollectionOp::RemoveFirst {
                self.builder.ins().iconst(types::I64, 0)
            } else {
                let length = self
                    .call_runtime(&abi::LIST_LEN, &[handle])?
                    .ok_or_else(|| Decline::new("length result"))?;
                let one = self.builder.ins().iconst(types::I64, 1);
                self.builder.ins().isub(length, one)
            };
            let bits = self
                .call_runtime(&abi::LIST_GET, &[handle, index])?
                .ok_or_else(|| Decline::new("list get result"))?;
            let symbol = if op == MirCollectionOp::RemoveFirst {
                &abi::LIST_REMOVE_FIRST
            } else {
                &abi::LIST_REMOVE_LAST
            };
            self.call_runtime(symbol, &[handle])?;
            (Some(self.element_value(bits, rep)), rep)
        } else {
            let symbol = if op == MirCollectionOp::RemoveFirst {
                &abi::LIST_REMOVE_FIRST
            } else {
                &abi::LIST_REMOVE_LAST
            };
            (self.call_runtime(symbol, &[handle])?, Rep::Opt)
        };

        self.finish_collection(destination, result)
    }

    /// Reversal mutates without a result slot.
    pub(super) fn collection_reverse_list_in_place(&mut self, handle: Value) -> Lowered<()> {
        self.call_runtime(&abi::LIST_REVERSE_IN_PLACE, &[handle])?;
        Ok(())
    }

    /// Retain NaN and signed-zero sign, like `f64::signum`.
    pub(super) fn collection_signum_float(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let one = self.builder.ins().f64const(1.0);
            let signed = self.builder.ins().fcopysign(one, handle);
            let nan = self.builder.ins().fcmp(FloatCC::Unordered, handle, handle);
            (
                Some(self.builder.ins().select(nan, handle, signed)),
                Rep::Float,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Lexicographic ordering requires matching carriers.
    pub(super) fn collection_compare_list(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
        handle: Value,
        rep: Rep,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("compare arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != rep {
                return Err(Decline::new("compare operand representation"));
            }
            (
                self.call_runtime(&abi::LIST_COMPARE, &[handle, other])?,
                Rep::Int,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Compute as float; round to destination width.
    pub(super) fn collection_scalar_math(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
        rep: Rep,
        function: MirMathFunction,
    ) -> Lowered<()> {
        let result = {
            let Some(destination) = destination else {
                return Err(Decline::new("scalar math without destination"));
            };
            let number = if rep == Rep::Int {
                self.builder.ins().fcvt_from_sint(types::F64, handle)
            } else {
                handle
            };
            let computed = match function {
                MirMathFunction::Abs => self.builder.ins().fabs(number),
                MirMathFunction::Sqrt => self.builder.ins().sqrt(number),
                // The direct libm imports drop the arena argument a host
                // runtime call takes; the kernel imports the same names.
                MirMathFunction::Exp => self.call_libm_unary("exp", number)?,
                MirMathFunction::Ln => self.call_libm_unary("log", number)?,
                MirMathFunction::Log10 => self.call_libm_unary("log10", number)?,
                MirMathFunction::Sin => self.call_libm_unary("sin", number)?,
                MirMathFunction::Cos => self.call_libm_unary("cos", number)?,
                MirMathFunction::Tan => self.call_libm_unary("tan", number)?,
                MirMathFunction::Cbrt => self.call_libm_unary("cbrt", number)?,
                MirMathFunction::Asin => self.call_libm_unary("asin", number)?,
                MirMathFunction::Acos => self.call_libm_unary("acos", number)?,
                MirMathFunction::Atan => self.call_libm_unary("atan", number)?,
                MirMathFunction::Sinh => self.call_libm_unary("sinh", number)?,
                MirMathFunction::Cosh => self.call_libm_unary("cosh", number)?,
                MirMathFunction::Tanh => self.call_libm_unary("tanh", number)?,
                // asinh, acosh and atanh stay on the runtime: std computes
                // them with Rust formulas, so a libm switch would change
                // program results. exp2, log2, expm1 and log1p keep their
                // runtime codes too.
                other => {
                    let code = match other {
                        MirMathFunction::Asinh => 13,
                        MirMathFunction::Acosh => 14,
                        MirMathFunction::Atanh => 15,
                        MirMathFunction::Exp2 => 16,
                        MirMathFunction::Log2 => 17,
                        MirMathFunction::Expm1 => 18,
                        MirMathFunction::Log1p => 19,
                        _ => 5,
                    };
                    let code = self.builder.ins().iconst(types::I32, code);
                    self.call_runtime(&abi::MATH_F64, &[code, number])?
                        .ok_or_else(|| Decline::new("math result"))?
                }
            };
            let rounded = if self.float_narrow_place(destination) == 1 {
                let narrow = self.builder.ins().fdemote(types::F32, computed);
                self.builder.ins().fpromote(types::F64, narrow)
            } else {
                computed
            };
            (Some(rounded), Rep::Float)
        };

        self.finish_collection(destination, result)
    }

    /// Use the common destination/discard path for tolerance tests.
    pub(super) fn collection_approximate_scalar(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let result = { self.approximate(args)? };

        self.finish_collection(destination, result)
    }

    /// Argmin/argmax returns an optional index.
    pub(super) fn collection_arg_extremum_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let flag = i64::from(op == MirCollectionOp::ArgMax);
            let flag = self.builder.ins().iconst(types::I32, flag);
            (
                self.call_runtime(&abi::LIST_ARG_EXTREMUM, &[handle, flag])?,
                Rep::Opt,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Set algebra requires another set operand.
    pub(super) fn collection_set_algebra(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("set algebra arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Set {
                return Err(Decline::new("set algebra operand"));
            }
            let code = match op {
                MirCollectionOp::Union => 0,
                MirCollectionOp::Intersection => 1,
                MirCollectionOp::Difference => 2,
                _ => 3,
            };
            let code = self.builder.ins().iconst(types::I32, code);
            (
                self.call_runtime(&abi::SET_ALGEBRA, &[handle, other, code])?,
                Rep::Set,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Subset/superset testing requires another set.
    pub(super) fn collection_set_relation(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            let [_, other] = args else {
                return Err(Decline::new("set algebra arity"));
            };
            let (other, other_rep) = self.scalar(other)?;
            if other_rep != Rep::Set {
                return Err(Decline::new("set algebra operand"));
            }
            let mode = i64::from(op == MirCollectionOp::IsSuperset);
            let mode = self.builder.ins().iconst(types::I32, mode);
            (
                self.call_runtime(&abi::SET_SUBSET, &[handle, other, mode])?,
                Rep::Bool,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Request a reversed copy, not mutation.
    pub(super) fn collection_reverse_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = {
            (
                self.call_runtime(&abi::LIST_REVERSED, &[handle])?,
                Rep::List,
            )
        };

        self.finish_collection(destination, result)
    }

    /// Request a sorted copy using tagged ordering.
    pub(super) fn collection_sort_list(
        &mut self,
        destination: Option<&MirPlace>,
        handle: Value,
    ) -> Lowered<()> {
        let result = { (self.call_runtime(&abi::LIST_SORTED, &[handle])?, Rep::List) };

        self.finish_collection(destination, result)
    }

    /// The bridge storage code a flat list and a tensor of `element` exchange cells under, or a named
    /// decline. A `u64` element can exceed the integer cell, so it stays declined, and a `d64`
    /// element stays declined because the flat-list exchange moves decimal handles while the
    /// tensor moves raw carriers.
    pub(super) fn flat_kind(&self, element: TypeId, what: &'static str) -> Lowered<i64> {
        if Self::element_is_decimal(self.state.input.types, element) {
            return Err(crate::lower::decline_not_yet!(
                "decimal_element",
                format!("decimal {what} element")
            ));
        }
        match tensor_kind_code(self.state.input.types, element) {
            Some(kind) => Ok(kind),
            None => Err(crate::lower::decline_not_yet!(
                "element",
                format!("{what} element")
            )),
        }
    }

    /// The bridge kind a flat list's cells fill a tensor under. An optional element
    /// (`T ∪ none` over a dense inner carrier) crosses as boxed cells under the
    /// optional kind — each list cell is an optional cell the bridge decodes to its
    /// inner carrier or the none value — while every other element keeps the dense
    /// kind `flat_kind` admits.
    #[allow(clippy::wrong_self_convention)]
    pub(super) fn from_flat_kind(&self, element: TypeId) -> Lowered<i64> {
        match optional_tensor_kind_code(self.state.input.types, element) {
            Some(kind) => Ok(kind),
            None => self.flat_kind(element, "tensor from flat"),
        }
    }

    /// Whether a tensor element is the stored decimal `d64`.
    pub(super) fn element_is_decimal(table: &TypeTable, element: TypeId) -> bool {
        matches!(
            table.get(element),
            Type::SizedNumeric(Primitive::Numerus, NumericWidth::D64)
        )
    }

    /// The raw cell carrier of a decimal tensor cell: the `d64` store policy
    /// (half-even at scale 8, trapped outside the `i64` carrier) applied before
    /// the bits cross to the bridge, whose decimal cells are raw `TAG_INT`
    /// carriers. The suffix names the cell store in the trap text.
    pub(super) fn decimal_cell_raw(&mut self, value: Value, what: &str) -> Lowered<Value> {
        let suffix = trap_text::d64_store_suffix(what);
        let data = self.state.string_data(suffix.as_bytes())?;
        let global = self
            .state
            .module
            .declare_data_in_func(data, self.builder.func);
        let pointer = self.builder.ins().symbol_value(self.state.pointer, global);
        let length = self
            .builder
            .ins()
            .iconst(types::I64, i64::try_from(suffix.len()).unwrap_or(0));
        self.call_runtime(&abi::DEC_CELL, &[value, pointer, length])?
            .ok_or_else(|| Decline::new("decimal tensor cell result"))
    }

    /// The (tag, bits) cells a tensor element of `element` crosses the bridge under.
    /// Decimal cells carry their raw stored carrier under `TAG_INT`; every other
    /// admitted element keeps its own tag and payload bits.
    pub(super) fn tensor_cell(
        &mut self,
        value: Value,
        rep: Rep,
        element: MirType,
        element_id: TypeId,
        what: &str,
    ) -> Lowered<(Value, Value)> {
        if Self::element_is_decimal(self.state.input.types, element_id) {
            let raw = self.decimal_cell_raw(value, what)?;
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_INT);
            return Ok((tag, raw));
        }
        let tag = self.cell_tag_value(rep, element)?;
        let bits = self.element_bits(value, rep);
        Ok((tag, bits))
    }

    /// Copy the cells of a tensor operand into a fresh list of `element`, defining `destination`.
    pub(super) fn tensor_to_list(
        &mut self,
        destination: &MirPlace,
        tensor: &MirOperand,
        element: TypeId,
    ) -> Lowered<()> {
        let (handle, handle_rep) = self.scalar(tensor)?;
        if handle_rep != Rep::Tensor {
            return Err(Decline::new("tensor flatten receiver"));
        }
        // A vector element of dense scalar lanes flattens into a list of lane lists: the
        // bridge reads each boxed vector and emits one `TAG_LIST` cell per element.
        if tensor_kind_code(self.state.input.types, element).is_none() {
            dense_vector_lanes(self.state.input.types, element).ok_or_else(|| {
                crate::lower::decline_not_yet!("tensor_flatten_element", "tensor flatten element")
            })?;
            let list_tag = self.builder.ins().iconst(types::I32, abi::TAG_LIST);
            let list = self
                .call_runtime(&abi::device::TENSOR_FLATTEN, &[handle, list_tag])?
                .ok_or_else(|| Decline::new("tensor flatten result"))?;
            return self.define_result(destination, Some(list), Rep::List);
        }
        let list = self.element_tensor_list(handle, element)?;
        self.define_result(destination, Some(list), Rep::List)
    }

    /// Read dense scalar cells in logical row-major order, retaining each element's display
    /// tag (notably binary32 and bool). Unsupported cell exchanges decline before execution.
    pub(super) fn dense_tensor_list(&mut self, handle: Value, element: TypeId) -> Lowered<Value> {
        self.flat_kind(element, "tensor flatten")?;
        self.tensor_cell_list(handle, element)
    }

    /// Like [`Self::dense_tensor_list`], but a `d64` tensor's raw carriers come back as decimal
    /// handles, the elements of a `list<d64>`; used where the list is the element-typed
    /// flatten or its display.
    pub(super) fn element_tensor_list(&mut self, handle: Value, element: TypeId) -> Lowered<Value> {
        if !Self::element_is_decimal(self.state.input.types, element) {
            self.flat_kind(element, "tensor flatten")?;
        }
        self.tensor_cell_list(handle, element)
    }

    fn tensor_cell_list(&mut self, handle: Value, element: TypeId) -> Lowered<Value> {
        let element_ty = MirType::semantic(element);
        let rep = rep_of(self.state.input.types, element_ty)?;
        let tag = self.cell_tag_value(rep, element_ty)?;
        self.call_runtime(&abi::device::TENSOR_FLATTEN, &[handle, tag])?
            .ok_or_else(|| Decline::new("tensor flatten result"))
    }

    /// The element type of a tensor-typed operand's storage, or a named decline.
    pub(super) fn tensor_element_type(&self, operand: &MirOperand) -> Lowered<TypeId> {
        let ty = self.operand_type(operand)?;
        match self.state.input.types.get(ty.semantic_id()) {
            Type::Tensor(element, _) | Type::Sparsa(element, _) => Ok(*element),
            _ => Err(Decline::new("tensor operand type")),
        }
    }
}

impl FunctionLower<'_, '_> {
    /// Checker-proven flat f64 access uses its current payload cell. Signed
    /// integer and bool accesses keep the generic path, whose check cost was
    /// lower on the list-heavy corpus workloads.
    pub(super) fn direct_list_cell(
        &self,
        projection: &MirProjection,
        current_rep: Rep,
        ty: MirType,
    ) -> Option<&'static RuntimeSymbol> {
        if current_rep != Rep::List || !matches!(projection, MirProjection::ProvenIndex(_)) {
            return None;
        }
        let mut ty = ty.semantic_id();
        loop {
            match self.state.input.types.get(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Array(element) => {
                    return match resolve(self.state.input.types, *element) {
                        Type::Primitive(Primitive::Fractus)
                        | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F64) => {
                            Some(&abi::LIST_F64_CELL)
                        }
                        _ => None,
                    };
                }
                _ => return None,
            }
        }
    }

    /// Read container/capture payload bits; unsupported projections decline.
    pub(super) fn read_projection_bits(
        &mut self,
        projection: &MirProjection,
        current: Value,
        current_rep: Rep,
        ty: MirType,
    ) -> Lowered<Value> {
        let bits = match projection {
            MirProjection::ClosureCapture {
                environment,
                source,
            } => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("capture of a non-environment"));
                }
                let (position, _, _) = self.capture_slot(*environment, *source)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("capture index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::SharedCell => {
                if current_rep != Rep::List {
                    return Err(Decline::new("cell projection of a non-cell"));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                self.call_runtime(&abi::LIST_GET, &[current, zero])?
            }
            MirProjection::VectorLane(lane) => {
                if current_rep != Rep::List {
                    return Err(Decline::new("lane of a non-vector"));
                }
                let lane = self.builder.ins().iconst(types::I64, i64::from(*lane));
                self.call_runtime(&abi::LIST_GET, &[current, lane])?
            }
            MirProjection::ComplexPart(part) => {
                if current_rep != Rep::Complex {
                    return Err(Decline::new("complex part of a non-complex"));
                }
                let sym = match part {
                    radix_mir::MirComplexPart::Real => &abi::COMPLEX_RE,
                    radix_mir::MirComplexPart::Imag => &abi::COMPLEX_IM,
                };
                let f = self
                    .call_runtime(sym, &[current])?
                    .ok_or_else(|| Decline::new("complex part result"))?;
                Some(
                    self.builder
                        .ins()
                        .bitcast(types::I64, MemFlagsData::new(), f),
                )
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index)
                if current_rep == Rep::Tensor =>
            {
                let Type::Tensor(element, _) = resolve(self.state.input.types, ty.semantic_id())
                else {
                    return Err(Decline::new("index of a non-tensor"));
                };
                // A vector element of dense scalar lanes reads as a fresh list of its lane cells,
                // the register-vector representation; any other element without a dense or
                // packed carrier has no host read.
                if tensor_kind_code(self.state.input.types, *element).is_none()
                    && dense_vector_lanes(self.state.input.types, *element).is_none()
                    && packed_tensor_kind_code(self.state.input.types, *element).is_none()
                {
                    return Err(crate::lower::decline_not_yet!(
                        "tensor_index_element_representation",
                        "tensor index element representation"
                    ));
                }
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("tensor index representation"));
                }
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                // A MIR index projection is a linear logical index, not a coordinate list.
                // Keep residency/view handling in the bridge without allocating a list per lane.
                let bits = self
                    .call_runtime(&abi::device::TENSOR_INDEX, &[current, index])?
                    .ok_or_else(|| Decline::new("tensor projection result"))?;
                let bits =
                    if rep_of(self.state.input.types, MirType::semantic(*element))? == Rep::Dec {
                        self.decimal_operand(bits, Rep::Int, true)?
                    } else {
                        bits
                    };
                Some(bits)
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index)
                if current_rep == Rep::Map =>
            {
                let (key_ty, value_ty) = self.map_types(ty)?;
                let (key, key_rep) = self.element_operand(index, key_ty)?;
                let tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits(key, key_rep);
                // EDGE: an open-data map built by the host (a leaf reply record) keeps its values
                // raw-tagged, while native code stores each `value` as a box. The open read boxes
                // a raw entry and passes a boxed one through, so both read as the same `value`.
                if matches!(
                    resolve(self.state.input.types, value_ty.semantic_id()),
                    Type::Primitive(Primitive::Valor | Primitive::Json)
                ) {
                    // A present key may hold none (a null box), so membership, not the read,
                    // decides the missing-key trap.
                    let present = self
                        .call_runtime(&abi::MAP_HAS, &[current, tag, key])?
                        .ok_or_else(|| Decline::new("open map membership result"))?;
                    let zero = self.builder.ins().iconst(types::I8, 0);
                    let missing = self.builder.ins().icmp(IntCC::Equal, present, zero);
                    self.trap_if(missing, trap_text::MAP_MISSING_KEY)?;
                    self.call_runtime(&abi::MAP_GET_OPEN, &[current, tag, key])?
                } else {
                    self.call_runtime(&abi::MAP_GET, &[current, tag, key])?
                }
            }
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                if current_rep != Rep::List && current_rep != Rep::Tuple {
                    return Err(Decline::new("index of a non-list"));
                }
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    self.call_runtime(&abi::LIST_RANGE, &[current, index_val])?
                } else {
                    let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                    if let Some(cell_abi) = self.direct_list_cell(projection, current_rep, ty) {
                        let cell = self
                            .call_runtime(cell_abi, &[current, index])?
                            .ok_or_else(|| Decline::new("typed list cell result"))?;
                        Some(
                            self.builder
                                .ins()
                                .load(types::I64, MemFlagsData::new(), cell, 0),
                        )
                    } else {
                        self.call_runtime(&abi::LIST_GET, &[current, index])?
                    }
                }
            }
            MirProjection::Field(name) => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("field of a non-genus"));
                }
                let (position, _) = self.field_slot(ty, *name)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::VariantField { variant, field } => {
                if current_rep != Rep::Record {
                    return Err(Decline::new("variant field of a non-enum"));
                }
                let (position, _) = self.variant_slot_for_type(ty, *variant, *field)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                self.call_runtime(&abi::RECORD_GET, &[current, position])?
            }
            MirProjection::MatrixCell { row, column } => {
                let index = self.matrix_cell_index(ty, *row, *column)?;
                self.call_runtime(&abi::LIST_GET, &[current, index])?
            }
        }
        .ok_or_else(|| Decline::new("projection result"))?;
        Ok(bits)
    }

    /// Views retain storage identity and residency; only the descriptor gets a fresh handle.
    fn tensor_view(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (symbol, count) = match op {
            MirCollectionOp::TensorSliceNd => (&abi::device::TENSOR_SLICE_ND, 6),
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_view_operation",
                    "tensor view operation"
                ));
            }
        };
        if args.len() != count {
            return Err(Decline::new("tensor view arity"));
        }
        let mut values = Vec::with_capacity(count);
        for (index, operand) in args.iter().enumerate() {
            let (value, rep) = self.scalar(operand)?;
            let expected = if index == 0 { Rep::Tensor } else { Rep::List };
            if rep != expected {
                return Err(Decline::new("tensor view operand"));
            }
            values.push(value);
        }
        let handle = self.call_runtime(symbol, &values)?;
        self.finish_collection(destination, (handle, Rep::Tensor))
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
            MirCollectionOp::TensorTranspose => {
                let [receiver] = args else {
                    return Err(Decline::new("tensor transpose arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("tensor transpose receiver"));
                }
                let transposed = self
                    .call_runtime(&abi::device::TENSOR_TRANSPOSE, &[handle])?
                    .ok_or_else(|| Decline::new("tensor transpose result"))?;
                self.finish_collection(destination, (Some(transposed), Rep::Tensor))
            }
            MirCollectionOp::TensorSliceNd => self.tensor_view(destination, op, args),
            MirCollectionOp::TensorSlice => {
                if !matches!(args.len(), 3 | 4) {
                    return Err(Decline::new("tensor slice arity"));
                }
                let (handle, rep) = self.scalar(&args[0])?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("tensor slice receiver"));
                }
                let mut bounds = Vec::with_capacity(4);
                for operand in &args[1..] {
                    let (value, rep) = self.scalar(operand)?;
                    if rep != Rep::Int {
                        return Err(Decline::new("tensor slice bound"));
                    }
                    bounds.push(value);
                }
                let step = bounds
                    .get(2)
                    .copied()
                    .unwrap_or_else(|| self.builder.ins().iconst(types::I64, 1));
                let view = self.call_runtime(
                    &abi::device::TENSOR_SLICE,
                    &[handle, bounds[0], bounds[1], step],
                )?;
                self.finish_collection(destination, (view, Rep::Tensor))
            }
            MirCollectionOp::TensorShift => {
                let [receiver, shift] = args else {
                    return Err(Decline::new("tensor shift arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("tensor shift receiver"));
                }
                let (shift, shift_rep) = self.scalar(shift)?;
                if shift_rep != Rep::List {
                    return Err(Decline::new("tensor shift offsets"));
                }
                let view = self
                    .call_runtime(&abi::device::TENSOR_SHIFT, &[handle, shift])?
                    .ok_or_else(|| Decline::new("tensor shift result"))?;
                self.finish_collection(destination, (Some(view), Rep::Tensor))
            }
            MirCollectionOp::TensorCopyInto => {
                let [destination, source] = args else {
                    return Err(Decline::new("tensor copy-into arity"));
                };
                let (destination, destination_rep) = self.scalar(destination)?;
                let (source, source_rep) = self.scalar(source)?;
                if destination_rep != Rep::Tensor || source_rep != Rep::Tensor {
                    return Err(Decline::new("tensor copy-into operands"));
                }
                self.call_runtime(&abi::device::TENSOR_COPY_INTO, &[destination, source])?;
                Ok(())
            }
            MirCollectionOp::TensorMean => {
                let [receiver] = args else {
                    return Err(Decline::new("tensor mean arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("tensor mean receiver"));
                }
                let mean = self.call_runtime(&abi::device::TENSOR_MEAN, &[handle])?;
                self.finish_collection(destination, (mean, Rep::Float))
            }
            MirCollectionOp::TensorReshape
            | MirCollectionOp::TensorExpand
            | MirCollectionOp::TensorMaterialize => {
                let Some(receiver) = args.first() else {
                    return Err(Decline::new("tensor view arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("tensor view receiver"));
                }
                let result = if matches!(
                    op,
                    MirCollectionOp::TensorReshape | MirCollectionOp::TensorExpand
                ) {
                    let [_, shape] = args else {
                        return Err(Decline::new("tensor reshape arity"));
                    };
                    let (shape, rep) = self.scalar(shape)?;
                    if rep != Rep::List {
                        return Err(Decline::new("tensor reshape shape"));
                    }
                    let symbol = if op == MirCollectionOp::TensorExpand {
                        &abi::device::TENSOR_EXPAND
                    } else {
                        &abi::device::TENSOR_RESHAPE
                    };
                    self.call_runtime(symbol, &[handle, shape])?
                } else {
                    if args.len() != 1 {
                        return Err(Decline::new("tensor materialize arity"));
                    }
                    let symbol = if op == MirCollectionOp::TensorTranspose {
                        &abi::device::TENSOR_TRANSPOSE
                    } else {
                        &abi::device::TENSOR_MATERIALIZE
                    };
                    self.call_runtime(symbol, &[handle])?
                };
                self.finish_collection(destination, (result, Rep::Tensor))
            }
            MirCollectionOp::SparseDensify => {
                let [receiver] = args else {
                    return Err(Decline::new("sparse densify arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("sparse densify receiver"));
                }
                self.finish_collection(destination, (Some(handle), rep))
            }
            MirCollectionOp::SparseNonzeroCount => {
                let [receiver] = args else {
                    return Err(Decline::new("sparse nonzero-count arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("sparse nonzero-count receiver"));
                }
                let count = self.call_runtime(&abi::device::SPARSE_NONZERO_COUNT, &[handle])?;
                self.finish_collection(destination, (count, Rep::Int))
            }
            MirCollectionOp::TensorRank => {
                let [receiver] = args else {
                    return Err(Decline::new("tensor rank arity"));
                };
                let (handle, rep) = self.scalar(receiver)?;
                if rep != Rep::Tensor {
                    return Err(Decline::new("tensor rank receiver"));
                }
                let rank = self.call_runtime(&abi::device::TENSOR_RANK, &[handle])?;
                self.finish_collection(destination, (rank, Rep::Int))
            }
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
                let (shape, shape_rep) = self.scalar(shape)?;
                if shape_rep != Rep::List {
                    return Err(Decline::new("tensor create shape operand"));
                }
                // A vector element of dense scalar lanes repeats its fill vector per cell
                // through the lanes-aware bridge symbol; the storage keeps boxed vectors,
                // as the interpreter's own construction does.
                if tensor_kind_code(self.state.input.types, *element).is_none()
                    && packed_tensor_kind_code(self.state.input.types, *element).is_none()
                {
                    let (lane_kind, lanes) = dense_vector_lanes(self.state.input.types, *element)
                        .ok_or_else(|| {
                        crate::lower::decline_not_yet!(
                            "tensor_create_element",
                            "tensor create element"
                        )
                    })?;
                    let (fill_list, fill_rep) = self.scalar(fill)?;
                    if fill_rep != Rep::List {
                        return Err(crate::lower::decline_not_yet!(
                            "tensor_create_vector_fill",
                            "tensor create vector fill"
                        ));
                    }
                    let lane_kind = self.builder.ins().iconst(types::I64, lane_kind);
                    let lanes = self.builder.ins().iconst(types::I32, i64::from(lanes));
                    let handle = self
                        .call_runtime(
                            &abi::device::TENSOR_CREATE_LANES,
                            &[fill_list, shape, lane_kind, lanes],
                        )?
                        .expect("tensor create returns a handle");
                    return self.define_result(destination, Some(handle), Rep::Tensor);
                }
                let kind = tensor_kind_code(self.state.input.types, *element)
                    .or_else(|| packed_tensor_kind_code(self.state.input.types, *element))
                    .ok_or_else(|| {
                        crate::lower::decline_not_yet!(
                            "tensor_create_element",
                            "tensor create element"
                        )
                    })?;
                let element_ty = MirType::semantic(*element);
                let (fill, rep) = self.element_operand(fill, element_ty)?;
                let (tag, bits) =
                    self.tensor_cell(fill, rep, element_ty, *element, "tensor fill")?;
                let kind = self.builder.ins().iconst(types::I64, kind);
                let handle = self
                    .call_runtime(&abi::device::TENSOR_CREATE, &[tag, bits, shape, kind])?
                    .expect("tensor create returns a handle");
                self.define_result(destination, Some(handle), Rep::Tensor)
            }
            MirCollectionOp::TensorGet | MirCollectionOp::SparseGet => {
                let [receiver, index] = args else {
                    return Err(Decline::new("tensor get arity"));
                };
                let Some(destination) = destination else {
                    return Err(Decline::new("tensor get without destination"));
                };
                let optional = matches!(
                    self.state.input.types.get(call.return_ty.semantic_id()),
                    Type::Option(_)
                );
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor get receiver"));
                }
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::List {
                    return Err(Decline::new("tensor get index operand"));
                }
                let element = self.tensor_element_type(receiver)?;
                // A vector element reads as a fresh list of its lane cells; only lanes the
                // bridge can carry as dense scalars qualify, and an optional read stays
                // declined.
                if matches!(resolve(self.state.input.types, element), Type::Vector(..))
                    && (optional || dense_vector_lanes(self.state.input.types, element).is_none())
                {
                    return Err(crate::lower::decline_not_yet!(
                        "vector_tensor_element_read",
                        "vector tensor element read"
                    ));
                }
                // A packed element read stays declined: the widened integer carrier has no
                // optional crossing yet.
                if optional && packed_tensor_kind_code(self.state.input.types, element).is_some() {
                    return Err(crate::lower::decline_not_yet!(
                        "packed_tensor_optional_read",
                        "packed tensor optional read"
                    ));
                }
                if optional {
                    let value = self
                        .call_runtime(&abi::device::TENSOR_GET_OPT, &[handle, index])?
                        .ok_or_else(|| Decline::new("optional tensor get result"))?;
                    return self.define_result(destination, Some(value), Rep::Opt);
                }
                let rep = rep_of(self.state.input.types, MirType::semantic(element))?;
                let bits = self
                    .call_runtime(&abi::device::TENSOR_GET, &[handle, index])?
                    .expect("tensor get returns bits");
                // A decimal cell crosses as its raw stored carrier; rebuild the
                // decimal handle around it.
                let value = if rep == Rep::Dec {
                    self.decimal_operand(bits, Rep::Int, true)?
                } else {
                    self.element_value(bits, rep)
                };
                self.define_result(destination, Some(value), rep)
            }
            MirCollectionOp::TensorSet | MirCollectionOp::SparseSet => {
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
                let (tag, bits) =
                    self.tensor_cell(value, rep, element_ty, element, "tensor cell store")?;
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::List {
                    return Err(Decline::new("tensor set index operand"));
                }
                self.call_runtime(&abi::device::TENSOR_SET, &[handle, index, tag, bits])?;
                Ok(())
            }
            MirCollectionOp::TensorFill => {
                let [receiver, fill] = args else {
                    return Err(Decline::new("tensor fill arity"));
                };
                let (handle, handle_rep) = self.scalar(receiver)?;
                if handle_rep != Rep::Tensor {
                    return Err(Decline::new("tensor fill receiver"));
                }
                let element = self.tensor_element_type(receiver)?;
                if record_tensor_kind_code(self.state.input.types, element).is_some() {
                    return Err(crate::lower::decline_not_yet!(
                        "tensor_fill_record_element",
                        "tensor fill record element"
                    ));
                }
                let element_ty = MirType::semantic(element);
                // A tensor fill operand is the row broadcast with the AIR `Fill` shape
                // semantics: the fill tensor's shape must equal the receiver's shape
                // without its last axis, and each fill cell fills one row of that last
                // axis (the expansion of a last-axis reduction). The runtime checks the
                // shape rule and traps a mismatch; the lowering checks only what the
                // static types carry: both elements must be the same dense scalar kind.
                if let Type::Tensor(fill_element, _) = resolve(
                    self.state.input.types,
                    self.operand_type(fill)?.semantic_id(),
                ) {
                    if tensor_kind_code(self.state.input.types, element).is_none()
                        || *fill_element != element
                    {
                        return Err(Decline::new("tensor fill broadcast element"));
                    }
                    let (fill_handle, fill_rep) = self.scalar(fill)?;
                    if fill_rep != Rep::Tensor {
                        return Err(Decline::new("tensor fill broadcast operand"));
                    }
                    let copy = self
                        .builder
                        .ins()
                        .iconst(types::I32, i64::from(destination.is_some()));
                    let filled = self.call_runtime(
                        &abi::device::TENSOR_FILL_ROW,
                        &[handle, fill_handle, copy],
                    )?;
                    return self.finish_collection(destination, (filled, Rep::Tensor));
                }
                if matches!(
                    resolve(
                        self.state.input.types,
                        self.operand_type(fill)?.semantic_id()
                    ),
                    Type::Vector(..)
                ) {
                    return Err(crate::lower::decline_not_yet!(
                        "tensor_fill_vector_element",
                        "tensor fill vector element"
                    ));
                }
                let (value, rep) = self.element_operand(fill, element_ty)?;
                let (tag, bits) =
                    self.tensor_cell(value, rep, element_ty, element, "tensor fill")?;
                let copy = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(destination.is_some()));
                let filled =
                    self.call_runtime(&abi::device::TENSOR_FILL, &[handle, tag, bits, copy])?;
                self.finish_collection(destination, (filled, Rep::Tensor))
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
                let (list, list_rep) = self.scalar(flat)?;
                if list_rep != Rep::List {
                    return Err(Decline::new("tensor from flat source"));
                }
                let extents =
                    self.tensor_extents(call.return_ty, Some(shape), "tensor from flat")?;
                // A vector element of dense scalar lanes crosses as a list of lane lists; the
                // exact-count contract matches the scalar symbol, including the recoverable
                // count mismatch. A padded fill cannot carry a vector cell, so that form
                // declines by name. An optional element takes the scalar symbol under the
                // optional kind, so it is not a lane candidate.
                let optional_kind = optional_tensor_kind_code(self.state.input.types, *element);
                let packed_kind = packed_tensor_kind_code(self.state.input.types, *element);
                if tensor_kind_code(self.state.input.types, *element).is_none()
                    && optional_kind.is_none()
                    && packed_kind.is_none()
                {
                    let (lane_kind, lanes) = dense_vector_lanes(self.state.input.types, *element)
                        .ok_or_else(|| {
                        crate::lower::decline_not_yet!(
                            "tensor_from_flat_element",
                            "tensor from flat element"
                        )
                    })?;
                    if fill.is_some() {
                        return Err(crate::lower::decline_not_yet!(
                            "tensor_from_flat_padded_vector",
                            "tensor from flat padded vector"
                        ));
                    }
                    let lane_kind = self.builder.ins().iconst(types::I64, lane_kind);
                    let lanes = self.builder.ins().iconst(types::I32, i64::from(lanes));
                    let handle = self
                        .call_runtime(
                            &abi::device::TENSOR_FROM_FLAT_LANES,
                            &[list, extents, lane_kind, lanes],
                        )?
                        .ok_or_else(|| Decline::new("tensor from flat result"))?;
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let failed = self.builder.ins().icmp(IntCC::Equal, handle, zero);
                    let handle = self.finish_conversion(
                        handle,
                        Some((
                            failed,
                            convert::Failure::Call(&abi::device::TENSOR_FLAT_FAILURE),
                        )),
                        None,
                        Rep::Tensor,
                        None,
                    )?;
                    return self.define_result(destination, Some(handle), Rep::Tensor);
                }
                // A `d64` list element is a decimal handle; the bridge applies the store policy
                // and stores the raw carrier, so the tensor kind is the carrier's `i64`.
                let kind = if let Some(kind) = optional_kind {
                    kind
                } else if let Some(kind) = packed_kind {
                    kind
                } else if Self::element_is_decimal(self.state.input.types, *element) {
                    tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
                        crate::lower::decline_not_yet!(
                            "decimal_tensor_from_flat_element",
                            "decimal tensor from flat element"
                        )
                    })?
                } else {
                    self.flat_kind(*element, "tensor from flat")?
                };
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
            _ => Err(crate::lower::decline_not_yet!(
                "device_collection_operation",
                "device collection operation"
            )),
        }
    }

    /// Pass a serialized descriptor and the call's tagged operands to a shape bridge symbol.
    ///
    /// Each operand becomes one tagged cell of a fresh argument list, in order, so a descriptor's
    /// argument indexes name the same operands the interpreter's expression evaluator reads.
    fn shape_bridge_call(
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
        // Field axes read through projected operands, so the bridge sees only tensor handles.
        let (expression, args) = crate::abi::project_shape_size(expression, args)
            .ok_or_else(|| Decline::new("field-axis shape size over a non-place operand"))?;
        let bytes = crate::abi::encode_shape_size(&expression)
            .ok_or_else(|| Decline::new("field-axis shape size"))?;
        let extent = self.shape_bridge_call(&abi::device::TENSOR_SHAPE_SIZE, &bytes, &args)?;
        self.define_result(destination, extent, Rep::Float)
    }

    /// Evaluate one serialized shape-check obligation set against the call's operands. A failing
    /// check returns a text handle that a following `TryCall` routes to its error edge; if the
    /// check is not immediately guarding a failable call, the lowering keeps the fatal behavior.
    pub(super) fn tensor_shape_check(
        &mut self,
        check: &MirShapeCheck,
        args: &[MirOperand],
    ) -> Lowered<()> {
        // Field axes read through projected operands, so the bridge sees only tensor handles.
        let (check, args) = crate::abi::project_shape_check(check, args)
            .ok_or_else(|| Decline::new("field-axis shape check over a non-place operand"))?;
        let bytes = crate::abi::encode_shape_check(&check)
            .ok_or_else(|| Decline::new("field-axis shape check"))?;
        let error = self
            .shape_bridge_call(&abi::device::TENSOR_SHAPE_CHECK, &bytes, &args)?
            .ok_or_else(|| Decline::new("tensor shape check result"))?;
        self.pending_shape_error = Some(error);
        Ok(())
    }

    /// Multiply a rank-two tensor by a rank-two tensor or a vector through the
    /// tensor ABI, with the result element kind from the call's result type.
    pub(super) fn tensor_matmul(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [left, right] = args else {
            return Err(Decline::new("tensor matmul arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor matmul without destination"));
        };
        // TARGET: every finished dot product is stored under the declared element
        // width, not the collapsed cell carrier (see `tensor_store_kind_code`), so
        // the small widths cross under their own checked bridge codes and the host
        // matmul range-checks each completed cell, as the interpreter's per-element
        // store does.
        let kind = self.tensor_result_store_kind(call)?;
        let (left, left_rep) = self.scalar(left)?;
        if left_rep != Rep::Tensor {
            return Err(Decline::new("tensor matmul left operand"));
        }
        let (right, right_rep) = self.scalar(right)?;
        if right_rep != Rep::Tensor {
            return Err(Decline::new("tensor matmul right operand"));
        }
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(&abi::device::TENSOR_MATMUL, &[left, right, kind])?
            .expect("tensor matmul returns a handle");
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Carry row operations to the tensor bridge without splitting or interpreting a kernel.
    pub(super) fn tensor_rows(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let Some(receiver) = args.first() else {
            return Err(Decline::new("tensor row receiver"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor row receiver"));
        }
        let code = match op {
            MirCollectionOp::TensorSoftmax if args.len() == 1 => 0,
            MirCollectionOp::TensorCausalMaskedSoftmax if args.len() == 1 => 1,
            MirCollectionOp::TensorRmsNorm if args.len() == 4 => 2,
            MirCollectionOp::TensorLayerNorm if (3..=5).contains(&args.len()) => 3,
            MirCollectionOp::TensorCruxEntropia if args.len() == 2 => 4,
            MirCollectionOp::TensorNorm if args.len() == 1 => 5,
            MirCollectionOp::TensorGather if args.len() == 2 => 6,
            MirCollectionOp::TensorRope if args.len() == 4 => 7,
            MirCollectionOp::TensorRopeHalf if args.len() == 4 => 8,
            MirCollectionOp::TensorSumAxis if args.len() == 2 => 9,
            _ => return Err(Decline::new("tensor row operation arity")),
        };
        let mut axis = self.builder.ins().iconst(types::I64, -1);
        let mut epsilon = self.builder.ins().f64const(0.0);
        let mut gamma = self.builder.ins().iconst(types::I64, 0);
        let mut beta = gamma;
        if code == 9 {
            let (value, axis_rep) = self.scalar(&args[1])?;
            if axis_rep != Rep::Int {
                return Err(Decline::new("tensor sum axis representation"));
            }
            axis = value;
            let receiver_ty = self.operand_type(receiver)?;
            let Type::Tensor(source_element, source_shape) =
                resolve(self.state.input.types, receiver_ty.semantic_id())
            else {
                return Err(Decline::new("tensor sum axis receiver type"));
            };
            if !matches!(
                self.state.input.types.get_index(*source_shape),
                radix_types::IndexExpr::Tuple(axes) if axes.len() == 2
            ) {
                return Err(Decline::new("tensor sum axis requires rank two"));
            }
            if !matches!(
                resolve(self.state.input.types, *source_element),
                Type::Primitive(Primitive::Fractus)
                    | Type::SizedNumeric(Primitive::Fractus, NumericWidth::F32 | NumericWidth::F64)
            ) {
                return Err(Decline::new("tensor sum axis source element"));
            }
            let result_kind = self.tensor_result_kind(call)?;
            if !matches!(
                result_kind,
                abi::device::DENSE_KIND_F32 | abi::device::DENSE_KIND_F64
            ) {
                return Err(Decline::new("tensor sum axis result element"));
            }
            beta = self.builder.ins().iconst(types::I64, result_kind);
        } else if matches!(code, 2 | 3) {
            (axis, _) = self.scalar(&args[1])?;
            (epsilon, _) = self.scalar(&args[2])?;
            if let Some(argument) = args.get(3) {
                (gamma, _) = self.scalar(argument)?;
            }
            if let Some(argument) = args.get(4) {
                (beta, _) = self.scalar(argument)?;
            }
        } else if matches!(code, 4 | 6) {
            let (peer, peer_rep) = self.scalar(&args[1])?;
            if peer_rep != Rep::Tensor {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_row_peer",
                    "tensor row peer"
                ));
            }
            gamma = peer;
        } else if matches!(code, 7 | 8) {
            // The rotated width rides `axis`; the position operand is not read by the host.
            let (width, width_rep) = self.scalar(&args[2])?;
            let (table, table_rep) = self.scalar(&args[3])?;
            if width_rep != Rep::Int || table_rep != Rep::Tensor {
                return Err(Decline::new("tensor rope operands"));
            }
            axis = width;
            gamma = table;
        }
        let operation = self.builder.ins().iconst(types::I64, code);
        let result = self
            .call_runtime(
                &abi::device::TENSOR_ROWS,
                &[handle, operation, axis, epsilon, gamma, beta],
            )?
            .ok_or_else(|| Decline::new("tensor row result"))?;
        if code == 5 {
            // The norm crosses as binary64 bits; an integer tensor's norm truncates to its
            // integer result, as the runner's does.
            let norm = self
                .builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), result);
            match rep_of(self.state.input.types, call.return_ty)? {
                Rep::Float => self.finish_collection(destination, (Some(norm), Rep::Float)),
                Rep::Int => {
                    let whole = self.builder.ins().fcvt_to_sint_sat(types::I64, norm);
                    self.finish_collection(destination, (Some(whole), Rep::Int))
                }
                _ => Err(Decline::new("tensor norm result representation")),
            }
        } else if code == 4 {
            let result = self
                .builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), result);
            self.finish_collection(destination, (Some(result), Rep::Float))
        } else {
            self.finish_collection(destination, (Some(result), Rep::Tensor))
        }
    }

    /// Lower unary tensor math/activation calls through the host tensor bridge.
    pub(super) fn tensor_map(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor unary operation shape"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor unary receiver"));
        }
        let operation = match op {
            MirCollectionOp::TensorMath(function) => match function {
                MirMathFunction::Abs => 0,
                MirMathFunction::Sqrt => 1,
                MirMathFunction::Cbrt => 2,
                MirMathFunction::Exp => 3,
                MirMathFunction::Ln => 4,
                MirMathFunction::Log10 => 5,
                MirMathFunction::Sin => 6,
                MirMathFunction::Cos => 7,
                MirMathFunction::Tan => 8,
                MirMathFunction::Asin => 9,
                MirMathFunction::Acos => 10,
                MirMathFunction::Atan => 11,
                MirMathFunction::Sinh => 12,
                MirMathFunction::Cosh => 13,
                MirMathFunction::Tanh => 14,
                MirMathFunction::Asinh => 15,
                MirMathFunction::Acosh => 16,
                MirMathFunction::Atanh => 17,
                MirMathFunction::Exp2 => 18,
                MirMathFunction::Log2 => 19,
                MirMathFunction::Expm1 => 20,
                MirMathFunction::Log1p => 21,
            },
            MirCollectionOp::TensorRelu => 100,
            MirCollectionOp::TensorGelu => 101,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_unary_operator",
                    "tensor unary operator"
                ));
            }
        };
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor unary result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!(
                "tensor_unary_result_element",
                "tensor unary result element"
            )
        })?;
        let operation = self.builder.ins().iconst(types::I64, operation);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_MAP, &[handle, operation, kind])?
            .ok_or_else(|| Decline::new("tensor unary result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower binary tensor math over two equal-shape tensors through the host
    /// tensor bridge: op 0 is atan2 (`y` is the receiver, `x` the argument),
    /// op 1 is hypot. The bridge computes each element pair in f64 and a f32
    /// result element narrows per element.
    pub(super) fn tensor_map2(
        &mut self,
        destination: Option<&MirPlace>,
        function: MirBinaryMathFunction,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver, argument], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor binary operation shape"));
        };
        let (left, left_rep) = self.scalar(receiver)?;
        let (right, right_rep) = self.scalar(argument)?;
        if left_rep != Rep::Tensor || right_rep != Rep::Tensor {
            return Err(Decline::new("tensor binary receiver"));
        }
        let operation = match function {
            MirBinaryMathFunction::Atan2 => 0,
            MirBinaryMathFunction::Hypot => 1,
        };
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor binary result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!(
                "tensor_binary_result_element",
                "tensor binary result element"
            )
        })?;
        let operation = self.builder.ins().iconst(types::I64, operation);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_MAP2, &[left, right, operation, kind])?
            .ok_or_else(|| Decline::new("tensor binary result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower `tensor.ldexp(k)` with either a scalar integer exponent or an equal-shape integer
    /// tensor of exponents through the host tensor bridge.
    pub(super) fn tensor_ldexp(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver, exponent], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor ldexp operation shape"));
        };
        let (left, left_rep) = self.scalar(receiver)?;
        let (right, right_rep) = self.scalar(exponent)?;
        if left_rep != Rep::Tensor {
            return Err(Decline::new("tensor ldexp receiver"));
        }
        let Type::Tensor(element, _) =
            resolve(self.state.input.types, call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor ldexp result type"));
        };
        let kind = tensor_kind_code(self.state.input.types, *element)
            .or_else(|| packed_tensor_kind_code(self.state.input.types, *element))
            .ok_or_else(|| {
                crate::lower::decline_not_yet!(
                    "tensor_ldexp_result_element",
                    "tensor ldexp result element"
                )
            })?;
        let kind_val = self.builder.ins().iconst(types::I64, kind);
        let result = match right_rep {
            Rep::Int => {
                let unsigned_exp = self.operand_type(exponent).ok().is_some_and(|ty| {
                    is_unsigned_int_type(self.state.input.types, ty.semantic_id())
                });
                let unsigned_flag = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(unsigned_exp));
                self.call_runtime(
                    &abi::device::TENSOR_LDEXP_SCALAR,
                    &[left, right, unsigned_flag, kind_val],
                )?
                .ok_or_else(|| Decline::new("tensor ldexp scalar result"))?
            }
            Rep::Tensor => {
                let unsigned_exp = self.operand_type(exponent).ok().is_some_and(|ty| {
                    matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::Tensor(exp_elem, _)
                            if is_unsigned_int_type(self.state.input.types, *exp_elem)
                    )
                });
                let unsigned_flag = self
                    .builder
                    .ins()
                    .iconst(types::I32, i64::from(unsigned_exp));
                self.call_runtime(
                    &abi::device::TENSOR_LDEXP_TENSOR,
                    &[left, right, unsigned_flag, kind_val],
                )?
                .ok_or_else(|| Decline::new("tensor ldexp tensor result"))?
            }
            _ => return Err(Decline::new("tensor ldexp exponent representation")),
        };
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Lower whole-tensor equality, whose result is one scalar boolean.
    pub(super) fn tensor_whole_eq(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirLiftOp,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [left, right] = args else {
            return Err(Decline::new("whole tensor equality arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("whole tensor equality without destination"));
        };
        let (left, left_rep) = self.scalar(left)?;
        let (right, right_rep) = self.scalar(right)?;
        if left_rep != Rep::Tensor || right_rep != Rep::Tensor {
            return Err(Decline::new("whole tensor equality operands"));
        }
        let equal = self
            .call_runtime(&abi::device::TENSOR_WHOLE_EQ, &[left, right])?
            .ok_or_else(|| Decline::new("whole tensor equality result"))?;
        let result = if op == MirLiftOp::WholeNotEq {
            let zero = self.builder.ins().iconst(types::I8, 0);
            self.builder.ins().icmp(IntCC::Equal, equal, zero)
        } else {
            equal
        };
        self.define_result(destination, Some(result), Rep::Bool)
    }

    /// Resolve a pending shifted view under one built-in edge policy.
    ///
    /// The resolved view stays lazy: the bridge records the policy on the receiver's edge history,
    /// so reads map coordinates through the same descriptor helpers the runner uses. A custom
    /// policy is refused at capability time because it needs compiler-visible callbacks.
    pub(super) fn tensor_limes_builtin(
        &mut self,
        destination: Option<&MirPlace>,
        policy: MirBuiltinEdgePolicy,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([receiver], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor edge resolution shape"));
        };
        let (handle, rep) = self.scalar(receiver)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor edge resolution receiver"));
        }
        let code = match policy {
            MirBuiltinEdgePolicy::Clamp => 0,
            MirBuiltinEdgePolicy::Reflect => 1,
            MirBuiltinEdgePolicy::Wrap => 2,
        };
        let code = self.builder.ins().iconst(types::I64, code);
        let resolved = self
            .call_runtime(&abi::device::TENSOR_LIMES_BUILTIN, &[handle, code])?
            .ok_or_else(|| Decline::new("tensor edge resolution result"))?;
        self.define_result(destination, Some(resolved), Rep::Tensor)
    }

    /// Lower unary floating tensor square/cube root through the arithmetic bridge.
    pub(super) fn tensor_math(
        &mut self,
        destination: Option<&MirPlace>,
        function: MirMathFunction,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let op = match function {
            MirMathFunction::Sqrt => 9,
            MirMathFunction::Cbrt => 10,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_math_function",
                    "tensor math function"
                ));
            }
        };
        let [operand] = args else {
            return Err(Decline::new("tensor math arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor math without destination"));
        };
        let kind = self.tensor_result_kind(call)?;
        let (tag, bits) = self.tensor_lift_cell(operand, false)?;
        let zero_tag = self.builder.ins().iconst(types::I32, 0);
        let zero_bits = self.builder.ins().iconst(types::I64, 0);
        let op = self.builder.ins().iconst(types::I64, op);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self
            .call_runtime(
                &abi::device::TENSOR_ARITHMETIC,
                &[op, tag, bits, zero_tag, zero_bits, kind],
            )?
            .ok_or_else(|| Decline::new("tensor math result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    pub(super) fn tensor_absolute(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let ([operand], Some(destination)) = (args, destination) else {
            return Err(Decline::new("tensor absolute arity"));
        };
        let (handle, rep) = self.scalar(operand)?;
        if rep != Rep::Tensor {
            return Err(Decline::new("tensor absolute receiver"));
        }
        let kind = self.tensor_result_kind(call)?;
        let operation = self.builder.ins().iconst(types::I64, 0);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let result = self
            .call_runtime(&abi::device::TENSOR_MAP, &[handle, operation, kind])?
            .ok_or_else(|| Decline::new("tensor absolute result"))?;
        self.define_result(destination, Some(result), Rep::Tensor)
    }

    /// Apply one elementwise lift operator over a tensor and a tensor or
    /// broadcast scalar through the tensor ABI. Operands cross as tagged
    /// cells: a tensor carries its handle, a scalar its numeric carrier.
    pub(super) fn tensor_lift(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirLiftOp,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let (left, right) = match args {
            [left, right] => (left, right),
            [operand] if matches!(op, MirLiftOp::Neg | MirLiftOp::Not) => (operand, operand),
            _ => return Err(Decline::new("tensor lift arity")),
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor lift without destination"));
        };
        let kind = self.tensor_result_kind(call)?;
        // WHY: mask logic is the one lift family whose scalar peers are boolean, so
        // its cells admit the boolean carrier beside the numeric ones.
        let logic = matches!(op, MirLiftOp::Not | MirLiftOp::And | MirLiftOp::Or);
        let op = match op {
            MirLiftOp::Add => 0,
            MirLiftOp::Sub => 1,
            MirLiftOp::Mul => 2,
            MirLiftOp::Div => 3,
            MirLiftOp::Mod => 4,
            MirLiftOp::Neg => 5,
            MirLiftOp::TrueDiv => 6,
            MirLiftOp::Max => 7,
            MirLiftOp::Min => 8,
            MirLiftOp::Eq => 11,
            MirLiftOp::NotEq => 12,
            MirLiftOp::Lt => 13,
            MirLiftOp::Gt => 14,
            MirLiftOp::LtEq => 15,
            MirLiftOp::GtEq => 16,
            MirLiftOp::Not => 17,
            MirLiftOp::And => 18,
            MirLiftOp::Or => 19,
            MirLiftOp::Coalesce => 20,
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_lift_operator",
                    "tensor lift operator"
                ));
            }
        };
        // Only legacy arithmetic methods preserve unrounded intermediates.
        // Other collection operations (including clamp) retain the lifted width policy.
        let symbol = if matches!(
            call.intrinsic,
            radix_mir::MirIntrinsic::Collection(
                MirCollectionOp::TensorAdd
                    | MirCollectionOp::TensorSub
                    | MirCollectionOp::TensorMul
                    | MirCollectionOp::TensorDiv
                    | MirCollectionOp::TensorNeg
            )
        ) {
            &abi::device::TENSOR_METHOD
        } else if op <= 2 {
            &abi::device::TENSOR_LIFT
        } else {
            &abi::device::TENSOR_ARITHMETIC
        };
        let op = self.builder.ins().iconst(types::I64, op);
        let kind = self.builder.ins().iconst(types::I64, kind);
        let (left_tag, left_bits) = self.tensor_lift_cell(left, logic)?;
        let (right_tag, right_bits) = self.tensor_lift_cell(right, logic)?;
        let handle = self.call_runtime(
            symbol,
            &[op, left_tag, left_bits, right_tag, right_bits, kind],
        )?;
        let handle = handle.ok_or_else(|| Decline::new("tensor lift result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// Select tensor lanes by a boolean mask through the tensor ABI: the mask is a
    /// tensor handle, each branch a tensor of the mask's shape or a broadcast scalar
    /// cell, and both branches cross before the runtime reads every lane, so neither
    /// side is skipped. The result keeps the mask's shape under the call's element kind.
    pub(super) fn tensor_select(
        &mut self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        args: &[MirOperand],
    ) -> Lowered<()> {
        let [mask, then_value, else_value] = args else {
            return Err(Decline::new("tensor select arity"));
        };
        let Some(destination) = destination else {
            return Err(Decline::new("tensor select without destination"));
        };
        let kind = self.tensor_result_kind(call)?;
        let (mask_value, mask_rep) = self.scalar(mask)?;
        if mask_rep != Rep::Tensor {
            return Err(Decline::new("tensor select mask"));
        }
        let mask_tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(mask_rep)?);
        let mask_bits = self.element_bits_unpinned(mask_value, mask_rep);
        let (then_tag, then_bits) = self.tensor_lift_cell(then_value, true)?;
        let (else_tag, else_bits) = self.tensor_lift_cell(else_value, true)?;
        let kind = self.builder.ins().iconst(types::I64, kind);
        let handle = self.call_runtime(
            &abi::device::TENSOR_SELECT,
            &[
                mask_tag, mask_bits, then_tag, then_bits, else_tag, else_bits, kind,
            ],
        )?;
        let handle = handle.ok_or_else(|| Decline::new("tensor select result"))?;
        self.define_result(destination, Some(handle), Rep::Tensor)
    }

    /// One lift operand's tagged cell: a tensor carries its handle, a numeric
    /// scalar its carrier; anything else declines by name. Mask logic also
    /// admits the boolean scalar carrier, its only non-numeric peer.
    fn tensor_lift_cell(&mut self, operand: &MirOperand, logic: bool) -> Lowered<(Value, Value)> {
        let (value, rep) = self.scalar(operand)?;
        match rep {
            Rep::Tensor | Rep::Int | Rep::Float => {}
            Rep::Bool if logic => {}
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "tensor_lift_operand",
                    "tensor lift operand"
                ));
            }
        }
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(rep)?);
        let bits = self.element_bits_unpinned(value, rep);
        Ok((tag, bits))
    }

    /// The dense element kind code of a tensor call's result type, or a named
    /// decline for a non-tensor result or a non-dense element.
    fn tensor_result_kind(&self, call: &MirRuntimeCall) -> Lowered<i64> {
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor result type"));
        };
        tensor_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!("tensor_result_element", "tensor result element")
        })
    }

    /// The checked store kind code of a tensor call's result element: the declared
    /// width each finished cell is stored under, not the collapsed cell carrier.
    fn tensor_result_store_kind(&self, call: &MirRuntimeCall) -> Lowered<i64> {
        let Type::Tensor(element, _) = self.state.input.types.get(call.return_ty.semantic_id())
        else {
            return Err(Decline::new("tensor result type"));
        };
        tensor_store_kind_code(self.state.input.types, *element).ok_or_else(|| {
            crate::lower::decline_not_yet!("tensor_result_element", "tensor result element")
        })
    }
}

/// Whether `ty` is an unsigned fixed-width integer slot (`u1..u64`, including policy/ranged wrappers).
fn is_unsigned_int_type(table: &radix_types::TypeTable, ty: radix_types::TypeId) -> bool {
    match resolve(table, ty) {
        Type::SizedNumeric(Primitive::Numerus, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width)
        | Type::RangedInt { width, .. }
        | Type::WitnessRangedInt { width, .. } => width.is_unsigned_int(),
        _ => false,
    }
}

/// Binary float format for a scalar float/policy/ranged type, defaulting to `f64`.
fn float_format_of_type(
    table: &radix_types::TypeTable,
    ty: radix_types::TypeId,
) -> radix_types::FloatFormat {
    match resolve(table, ty) {
        Type::SizedNumeric(Primitive::Fractus, width)
        | Type::PolicyFloat(_, width)
        | Type::RangedFloat { width, .. } => width
            .float_format()
            .unwrap_or(radix_types::FloatFormat::F64),
        _ => radix_types::FloatFormat::F64,
    }
}
