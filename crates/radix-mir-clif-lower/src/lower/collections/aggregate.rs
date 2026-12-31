//! Aggregate construction lowering for lists, tuples, intervals, maps, sets, and records.

use crate::abi;
use crate::lower::{
    Decline, FunctionLower, InstBuilder, Lowered, MirAggregate, MirAggregateFields,
    MirAggregateItem, MirAggregateKind, MirNamedOperand, MirPlace, MirType, Primitive, Rep, Type,
    Value, rep_of, resolve, trap_text, types,
};

impl FunctionLower<'_, '_> {
    /// Preserve item order; spread requires lists, destination a whole slot.
    pub(in crate::lower) fn construct_array(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let (variable, slot_rep) = self.place_slot(destination)?;
        let open_literal = matches!(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            Type::Primitive(Primitive::Value)
        );
        if !open_literal && rep_of(self.state.input.types, aggregate.ty)? == Rep::PackedBytes {
            return self.construct_packed_byte_list(destination, aggregate);
        }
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
            return self.construct_matrix(destination, aggregate);
        }
        let list = if let Some(bits) = crate::lower::wide_limbs::wide_rep_bits(element_rep)
            && !items.is_empty()
        {
            let count = i64::try_from(items.len()).unwrap_or(0);
            let words = count.saturating_mul(crate::lower::wide_limbs::wide_slot_words(bits));
            let cap_val = self.builder.ins().iconst(types::I64, count);
            let words_val = self.builder.ins().iconst(types::I64, words);
            self.call_runtime(&abi::LIST_NEW_WIDE, &[cap_val, words_val])?
                .ok_or_else(|| Decline::new("list new wide result"))?
        } else {
            self.call_runtime(&abi::LIST_NEW, &[])?
                .ok_or_else(|| Decline::new("list new result"))?
        };
        for item in items {
            match item {
                MirAggregateItem::Operand(operand) => {
                    let (value, rep) = self.element_operand(operand, element)?;
                    let tag = self.cell_tag_value(element_rep, element)?;
                    self.push_list_element(list, tag, value, rep)?;
                }
                MirAggregateItem::Spread(operand) => {
                    let (source, rep) = self.scalar(operand)?;
                    let source = if rep == Rep::PackedBytes {
                        self.call_runtime(&abi::PACKED_BYTE_LIST_TO_LIST, &[source])?
                            .ok_or_else(|| Decline::new("spread packed byte list"))?
                    } else if rep != Rep::List {
                        return Err(Decline::new("spread of a non-list"));
                    } else {
                        source
                    };
                    self.call_runtime(&abi::LIST_EXTEND, &[list, source])?;
                }
            }
        }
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

    /// Construct an unboxed register matrix in row-major order.
    fn construct_matrix(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let element = self.element_type(aggregate.ty)?;
        let element_rep = rep_of(self.state.input.types, element)?;
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("matrix fields"));
        };
        let (rows, cols) = self.matrix_construct_cells(aggregate.ty, items)?;
        let matrix = self.matrix_new_carrier(rows, cols, element)?;
        if !items.is_empty() {
            let cells_ptr = self.matrix_cells_ptr(matrix);
            for (idx, item) in items.iter().enumerate() {
                let MirAggregateItem::Operand(operand) = item else {
                    return Err(Decline::new("matrix spread"));
                };
                let (value, rep) = self.element_operand(operand, element)?;
                let payload = self.encode_matrix_cell_payload(value, rep)?;
                let byte_offset =
                    i32::try_from(idx * 8).map_err(|_| Decline::new("matrix cell byte offset"))?;
                self.builder.ins().store(
                    cranelift_codegen::ir::MachMemFlags::new(),
                    payload,
                    cells_ptr,
                    byte_offset,
                );
            }
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Matrix {
            return Err(Decline::new("matrix destination representation"));
        }
        self.builder.def_var(variable, matrix);
        let _ = element_rep;
        Ok(())
    }

    /// Require exact heterogeneous arity; tuple spreads decline.
    pub(in crate::lower) fn construct_tuple(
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
        self.construct_tuple_fields(destination, items, &elements)
    }

    fn construct_tuple_fields(
        &mut self,
        destination: &MirPlace,
        items: &[MirAggregateItem],
        elements: &[radix_types::TypeId],
    ) -> Lowered<()> {
        if items.len() != elements.len() {
            return Err(Decline::new("tuple arity"));
        }
        let mut wide_words = 0_i64;
        for &element in elements {
            if let Ok(rep) = rep_of(self.state.input.types, MirType::semantic(element))
                && let Some(bits) = crate::lower::wide_limbs::wide_rep_bits(rep)
            {
                wide_words =
                    wide_words.saturating_add(crate::lower::wide_limbs::wide_slot_words(bits));
            }
        }
        let list = if wide_words > 0 {
            let cap_val = self
                .builder
                .ins()
                .iconst(types::I64, i64::try_from(elements.len()).unwrap_or(0));
            let words_val = self.builder.ins().iconst(types::I64, wide_words);
            self.call_runtime(&abi::LIST_NEW_WIDE, &[cap_val, words_val])?
                .ok_or_else(|| Decline::new("tuple list new wide result"))?
        } else {
            self.call_runtime(&abi::LIST_NEW, &[])?
                .ok_or_else(|| Decline::new("list new result"))?
        };
        for (item, &element) in items.iter().zip(elements) {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(crate::lower::decline_not_yet!(
                    "tuple_spread",
                    "tuple spread"
                ));
            };
            let element_ty = MirType::semantic(element);
            let (value, rep) = self.element_operand(operand, element_ty)?;
            let tag = self.cell_tag_value(rep, element_ty)?;
            self.push_list_element(list, tag, value, rep)?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tuple {
            return Err(Decline::new("tuple destination representation"));
        }
        self.define_slot(variable, list);
        Ok(())
    }

    pub(in crate::lower) fn construct_point(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let Type::Point(space_ref) = resolve(self.state.input.types, aggregate.ty.semantic_id())
        else {
            return Err(crate::lower::decline_not_yet!("point_type", "point type"));
        };
        if super::super::is_compact_point_space_ref(self.state.input.types, space_ref) {
            let fields = super::super::mapping_point_fields(self.state.input.types)
                .ok_or_else(|| Decline::new("mapping point payload type"))?;
            let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                return Err(Decline::new("mapping point fields"));
            };
            return self.construct_tuple_fields(destination, items, &fields);
        }
        if let Some(fields) =
            super::super::dependent_sum_point_fields(self.state.input.types, space_ref)
        {
            let MirAggregateFields::Ordered(items) = &aggregate.fields else {
                return Err(Decline::new("dependent sum point fields"));
            };
            return self.construct_tuple_fields(destination, items, &fields);
        }
        let Some(axes) = self.state.input.types.space_ref_axes(space_ref) else {
            return Err(crate::lower::decline_not_yet!(
                "point_domain",
                "point space domain"
            ));
        };
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("point fields"));
        };
        if items.len() != axes.len() {
            return Err(Decline::new("point arity"));
        }
        for &(_, axis_ty) in &axes {
            let rep = rep_of(self.state.input.types, MirType::semantic(axis_ty))?;
            if crate::lower::wide_limbs::is_wide_rep(rep) {
                return Err(crate::lower::decline_not_yet!(
                    "point_wide_axis",
                    "point with wide axis"
                ));
            }
        }
        let list = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("list new result"))?;
        for (item, &(_, axis_ty)) in items.iter().zip(&axes) {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(crate::lower::decline_not_yet!(
                    "point_spread",
                    "point spread"
                ));
            };
            let element_ty = MirType::semantic(axis_ty);
            let (value, rep) = self.element_operand(operand, element_ty)?;
            let tag = self.cell_tag_value(rep, element_ty)?;
            self.push_list_element(list, tag, value, rep)?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Tuple {
            return Err(Decline::new("point destination representation"));
        }
        self.define_slot(variable, list);
        Ok(())
    }

    pub(super) fn collection_sincos(
        &mut self,
        destination: Option<&MirPlace>,
        value: Value,
    ) -> Lowered<()> {
        let Some(destination) = destination else {
            return Ok(());
        };
        let ty = self.place_type(destination)?;
        let Type::Tuple(members) = resolve(self.state.input.types, ty.semantic_id()) else {
            return Err(Decline::new("sincos result type"));
        };
        let [sine, cosine] = members.as_slice() else {
            return Err(Decline::new("sincos result arity"));
        };
        let members = [*sine, *cosine];
        let pair = radix_clif_shared::math::lower_expansion(
            &mut self.builder,
            &radix_kir_math::circular::sincos(),
            &[value],
        )
        .map_err(Decline::new)?;
        let tuple = self
            .call_runtime(&abi::LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("sincos tuple result"))?;
        for (value, member) in pair.into_iter().zip(members) {
            let ty = MirType::semantic(member);
            let value = if matches!(
                resolve(self.state.input.types, member),
                Type::SizedNumeric(Primitive::Float, radix_types::NumericWidth::BF16)
            ) {
                self.round_param_float(value, radix_types::FloatFormat::BF16)?
            } else {
                self.round_float_cell(value, ty)?
            };
            let tag = self.cell_tag_value(Rep::Float, ty)?;
            self.push_list_element(tuple, tag, value, Rep::Float)?;
        }
        self.finish_collection(Some(destination), (Some(tuple), Rep::Tuple))
    }

    /// Integer `[start, end, inclusive]`; reversed bounds trap.
    pub(in crate::lower) fn construct_interval(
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
        let stride = self.interval_stride(start, end, step)?;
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

    fn interval_stride(
        &mut self,
        start: Value,
        end: Value,
        step: Option<&crate::lower::MirOperand>,
    ) -> Lowered<Option<Value>> {
        if let Some(step) = step {
            let (step, step_rep) = self.scalar(step)?;
            if step_rep != Rep::Int {
                return Err(Decline::new("interval step representation"));
            }
            let zero = self.builder.ins().iconst(types::I64, 0);
            let invalid =
                self.builder
                    .ins()
                    .icmp(crate::lower::IntCC::SignedLessThanOrEqual, step, zero);
            self.trap_if(invalid, trap_text::INTERVAL_STEP)?;
            return Ok(Some(step));
        }
        let reversed = self
            .builder
            .ins()
            .icmp(crate::lower::IntCC::SignedGreaterThan, start, end);
        self.trap_if(reversed, trap_text::INTERVAL_BOUNDS_MONOTONIC)?;
        Ok(None)
    }

    /// Build maps/sets/open objects; set values are dummy zeros.
    pub(in crate::lower) fn construct_map(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        let is_set = aggregate.kind == MirAggregateKind::Set;
        let dynamic = matches!(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            Type::Primitive(Primitive::Json | Primitive::Value)
        );
        // Ledgers share the tagged map carrier, but retain ordered equality/display at runtime.
        let kind = map_runtime_kind(
            resolve(self.state.input.types, aggregate.ty.semantic_id()),
            is_set,
        );
        let flag = self.builder.ins().iconst(types::I32, kind);
        let (entry_count, wide_words) = self.map_wide_storage_hint(aggregate, is_set, dynamic);
        let map = if wide_words > 0 {
            let cap_val = self.builder.ins().iconst(types::I64, entry_count);
            let words_val = self.builder.ins().iconst(types::I64, wide_words);
            self.call_runtime(&abi::MAP_NEW_WIDE, &[flag, cap_val, words_val])?
                .ok_or_else(|| Decline::new("map new wide result"))?
        } else {
            self.call_runtime(&abi::MAP_NEW, &[flag])?
                .ok_or_else(|| Decline::new("map new result"))?
        };
        if is_set {
            self.populate_set_entries(map, aggregate)?;
        } else {
            self.populate_map_entries(map, aggregate, dynamic)?;
        }
        self.define_map_destination(destination, map, is_set, dynamic)
    }

    fn map_wide_storage_hint(
        &self,
        aggregate: &MirAggregate,
        is_set: bool,
        dynamic: bool,
    ) -> (i64, i64) {
        if dynamic {
            return (0, 0);
        }
        if is_set {
            let Type::Set(element) = resolve(self.state.input.types, aggregate.ty.semantic_id())
            else {
                return (0, 0);
            };
            let words_per = rep_of(self.state.input.types, MirType::semantic(*element))
                .ok()
                .and_then(crate::lower::wide_limbs::wide_rep_bits)
                .map_or(0, crate::lower::wide_limbs::wide_slot_words);
            let count = match &aggregate.fields {
                MirAggregateFields::Ordered(items) => i64::try_from(items.len()).unwrap_or(0),
                _ => 0,
            };
            return (count, count.saturating_mul(words_per));
        }
        let Ok((key_ty, value_ty)) = self.map_types(aggregate.ty) else {
            return (0, 0);
        };
        let key_words = rep_of(self.state.input.types, key_ty)
            .ok()
            .and_then(crate::lower::wide_limbs::wide_rep_bits)
            .map_or(0, crate::lower::wide_limbs::wide_slot_words);
        let val_words = rep_of(self.state.input.types, value_ty)
            .ok()
            .and_then(crate::lower::wide_limbs::wide_rep_bits)
            .map_or(0, crate::lower::wide_limbs::wide_slot_words);
        let count = match &aggregate.fields {
            MirAggregateFields::Keyed(entries) => i64::try_from(entries.len()).unwrap_or(0),
            _ => 0,
        };
        (
            count,
            count.saturating_mul(key_words.saturating_add(val_words)),
        )
    }

    fn populate_set_entries(&mut self, map: Value, aggregate: &MirAggregate) -> Lowered<()> {
        let Type::Set(element) = resolve(self.state.input.types, aggregate.ty.semantic_id()) else {
            return Err(crate::lower::decline_not_yet!("set_type", "set type"));
        };
        let element = MirType::semantic(*element);
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("set fields"));
        };
        for item in items {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(crate::lower::decline_not_yet!("set_spread", "set spread"));
            };
            let (value, rep) = self.element_operand(operand, element)?;
            let tag = self.cell_tag_value(rep, element)?;
            let zero_tag = self.builder.ins().iconst(types::I32, 0);
            let zero = self.builder.ins().iconst(types::I64, 0);
            self.set_map_entry(map, tag, value, rep, zero_tag, zero, Rep::Int)?;
        }
        Ok(())
    }

    fn populate_map_entries(
        &mut self,
        map: Value,
        aggregate: &MirAggregate,
        dynamic: bool,
    ) -> Lowered<()> {
        let (key_ty, value_ty) = if dynamic {
            (
                MirType::semantic(self.state.input.types.primitive(Primitive::String)),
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
            let value_tag = self.cell_tag_value(value_rep, value_ty)?;
            self.set_map_entry(map, key_tag, key, key_rep, value_tag, value, value_rep)?;
        }
        Ok(())
    }

    fn define_map_destination(
        &mut self,
        destination: &MirPlace,
        map: Value,
        is_set: bool,
        dynamic: bool,
    ) -> Lowered<()> {
        let (variable, slot_rep) = self.place_slot(destination)?;
        if dynamic && slot_rep == Rep::Opt && !is_set {
            let boxed = self.wrap_some(map, Rep::Map)?;
            self.builder.def_var(variable, boxed);
            return Ok(());
        }
        let expected_rep = if is_set { Rep::Set } else { Rep::Map };
        if slot_rep != expected_rep {
            return Err(Decline::new("map destination representation"));
        }
        self.builder.def_var(variable, map);
        Ok(())
    }

    /// Use sorted-name layout; every field needs a value.
    pub(in crate::lower) fn construct_anonymous(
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
        let mut wide_words = 0_i64;
        for (_, field_ty) in &fields {
            if let Ok(rep) = rep_of(self.state.input.types, MirType::semantic(*field_ty))
                && let Some(bits) = crate::lower::wide_limbs::wide_rep_bits(rep)
            {
                wide_words =
                    wide_words.saturating_add(crate::lower::wide_limbs::wide_slot_words(bits));
            }
        }
        let name = self.text_literal(b"")?;
        let variant_flag = self.builder.ins().iconst(types::I32, 0);
        let record = self.alloc_record(name, variant_flag, fields.len(), wide_words)?;
        for item in supplied {
            let field = self.state.input.interner.resolve(item.name).to_owned();
            let (position, (_, field_ty)) = fields
                .iter()
                .enumerate()
                .find(|(_, (name, _))| name == &field)
                .ok_or_else(|| Decline::new("record field missing from type"))?;
            let field_ty = MirType::semantic(*field_ty);
            let (value, rep) = self.element_operand(&item.value, field_ty)?;
            let tag = self.cell_tag_value(rep, field_ty)?;
            self.set_record_field(record, position, &field, tag, value, rep, false)?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("record destination representation"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Use metadata field order; omitted optionals become none.
    pub(in crate::lower) fn construct_struct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Lowered<()> {
        if aggregate.kind == MirAggregateKind::Record {
            return self.construct_anonymous(destination, aggregate);
        }
        let supplied: &[MirNamedOperand] = match &aggregate.fields {
            MirAggregateFields::Named(supplied) => supplied,
            MirAggregateFields::Ordered(items) if items.is_empty() => &[],
            _ => return Err(Decline::new("struct fields")),
        };
        let record = self.named_aggregate(
            aggregate.kind.clone(),
            aggregate.ty,
            |lower, field, ty, variant| lower.struct_field_value(supplied, field, ty, variant),
        )?;
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::Record {
            return Err(Decline::new("genus destination representation"));
        }
        self.builder.def_var(variable, record);
        Ok(())
    }

    /// Ordinary MIR construction and generated fault exits must use the same
    /// variant name, physical layout, field tags and allocation protocol.
    pub(in crate::lower) fn named_aggregate(
        &mut self,
        kind: MirAggregateKind,
        ty: MirType,
        mut field_value: impl FnMut(
            &mut Self,
            radix_lexer::Symbol,
            MirType,
            bool,
        ) -> Lowered<(Value, Rep)>,
    ) -> Lowered<Value> {
        let (def, variant) = match kind {
            MirAggregateKind::Struct(def) => (def, false),
            MirAggregateKind::EnumVariant(def) => (def, true),
            _ => return Err(Decline::new("struct kind")),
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
        let mut wide_words = 0_i64;
        for field in &order {
            let field_ty = if variant {
                self.variant_slot_for_type(ty, def, *field)?.1
            } else {
                self.field_slot(ty, *field)?.1
            };
            if let Ok(rep) = rep_of(self.state.input.types, field_ty)
                && let Some(bits) = crate::lower::wide_limbs::wide_rep_bits(rep)
            {
                wide_words =
                    wide_words.saturating_add(crate::lower::wide_limbs::wide_slot_words(bits));
            }
        }
        let name = self.text_literal(name.as_bytes())?;
        let variant_flag = self.builder.ins().iconst(types::I32, i64::from(variant));
        let record = self.alloc_record(name, variant_flag, order.len(), wide_words)?;
        for (position, field) in order.iter().enumerate() {
            let field_ty = if variant {
                self.variant_slot_for_type(ty, def, *field)?.1
            } else {
                self.field_slot(ty, *field)?.1
            };
            let (value, rep) = field_value(self, *field, field_ty, variant)?;
            let field_name = self.state.input.interner.resolve(*field).to_owned();
            let tag = self.cell_tag_value(rep, field_ty)?;
            self.set_record_field(record, position, &field_name, tag, value, rep, false)?;
        }
        Ok(record)
    }

    /// Allocate a runtime record, pre-reserving known field capacity (and any
    /// wide-limb storage) via `RECORD_NEW_WIDE` to avoid growth reallocations.
    ///
    /// PERF: `RECORD_NEW_WIDE` accepts `wide_words == 0`, allocating zero
    /// `wide_storage` while sizing `fields` and `display_order` once. Empty
    /// records stay on `RECORD_NEW`.
    fn alloc_record(
        &mut self,
        name: Value,
        variant_flag: Value,
        field_count: usize,
        wide_words: i64,
    ) -> Lowered<Value> {
        if field_count > 0 || wide_words > 0 {
            let cap = self
                .builder
                .ins()
                .iconst(types::I64, i64::try_from(field_count).unwrap_or(0));
            let words = self.builder.ins().iconst(types::I64, wide_words);
            self.call_runtime(&abi::RECORD_NEW_WIDE, &[name, variant_flag, cap, words])?
                .ok_or_else(|| Decline::new("record new wide result"))
        } else {
            self.call_runtime(&abi::RECORD_NEW, &[name, variant_flag])?
                .ok_or_else(|| Decline::new("record new result"))
        }
    }

    fn struct_field_value(
        &mut self,
        supplied: &[MirNamedOperand],
        field: radix_lexer::Symbol,
        field_ty: MirType,
        variant: bool,
    ) -> Lowered<(Value, Rep)> {
        match supplied.iter().find(|item| item.name == field) {
            Some(_) if variant && rep_of(self.state.input.types, field_ty)? == Rep::Unit => {
                Ok((self.builder.ins().iconst(types::I64, 0), Rep::Unit))
            }
            Some(item) => self.element_operand(&item.value, field_ty),
            None if rep_of(self.state.input.types, field_ty)? == Rep::Opt => {
                Ok((self.builder.ins().iconst(types::I64, 0), Rep::Opt))
            }
            None => Err(Decline::new("genus field without a value")),
        }
    }
}

/// Runtime map-kind tag distinguishing ledgers, sets, and ordinary maps.
pub(super) fn map_runtime_kind(ty: &Type, is_set: bool) -> i64 {
    if matches!(ty, Type::Ledger(..)) {
        abi::MAP_KIND_LEDGER
    } else {
        i64::from(is_set)
    }
}
