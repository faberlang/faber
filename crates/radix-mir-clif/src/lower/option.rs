//! Optional values: wrapping, coercion, coalescing, option operations and option chains.

use super::{
    BitsWidth, BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCallee,
    MirConstant, MirOperand, MirOptionChainLink, MirOptionOp, MirType, Primitive, Rep, Type, Value,
    abi, rep_of, resolve, trap_text, types,
};

impl FunctionLower<'_, '_> {
    /// Choose an already-computed fallback on none, unboxing as needed.
    pub(super) fn coalesce(
        &mut self,
        lhs: (Value, Rep),
        rhs: (Value, Rep),
        result: Rep,
    ) -> Lowered<(Value, Rep)> {
        if lhs.1 != Rep::Opt {
            let value = self.coerce(lhs.0, lhs.1, result)?;
            return Ok((value, result));
        }
        if result == Rep::Opt {
            let fallback = self.coerce(rhs.0, rhs.1, Rep::Opt)?;
            let zero = self.builder.ins().iconst(types::I64, 0);
            let none = self.builder.ins().icmp(IntCC::Equal, lhs.0, zero);
            let picked = self.builder.ins().select(none, fallback, lhs.0);
            return Ok((picked, Rep::Opt));
        }
        if rhs.1 != result {
            return Err(Decline::new("coalesce fallback representation"));
        }
        let fallback = self.element_bits_unpinned(rhs.0, result)?;
        let bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[lhs.0, fallback])?
            .ok_or_else(|| Decline::new("coalesce result"))?;
        Ok((self.element_value(bits, result), result))
    }

    /// Select optional boxing/tests/reads at the declared carrier.
    pub(super) fn option_op(&mut self, op: &MirOptionOp, ty: MirType) -> Lowered<(Value, Rep)> {
        let result = rep_of(self.state.input.types, ty)?;
        match op {
            MirOptionOp::None => Ok((self.builder.ins().iconst(types::I64, 0), Rep::Opt)),
            MirOptionOp::Some(operand) => {
                let (value, rep) = self.scalar(operand)?;
                // Open data is already a tagged nullable handle. Wrapping it again
                // changes its dynamic tag and makes coalesce/unwrapping observe a box.
                if rep == Rep::Opt
                    && self
                        .state
                        .input
                        .types
                        .nullable_inner(ty.semantic_id())
                        .is_some_and(|inner| {
                            matches!(
                                resolve(self.state.input.types, inner),
                                Type::Primitive(Primitive::Json | Primitive::Value)
                            )
                        })
                    && self.json_transfer_type(operand).is_ok_and(|source| {
                        matches!(
                            resolve(self.state.input.types, source.semantic_id()),
                            Type::Primitive(Primitive::Json | Primitive::Value)
                        )
                    })
                {
                    // A boxed null is a valid open-data handle, but unlike the
                    // ordinary null handle it is nonzero at the option boundary.
                    if self
                        .state
                        .input
                        .types
                        .nullable_inner(ty.semantic_id())
                        .is_some_and(|inner| {
                            matches!(
                                resolve(self.state.input.types, inner),
                                Type::Primitive(Primitive::Json)
                            )
                        })
                    {
                        return Ok((self.wrap_optional_json(value)?, Rep::Opt));
                    }
                    return Ok((value, Rep::Opt));
                }
                Ok((
                    self.wrap_some_operand(operand, value, rep, None, Some(ty))?,
                    Rep::Opt,
                ))
            }
            MirOptionOp::IsNil(operand) | MirOptionOp::IsNotNil(operand) => {
                let (value, rep) = self.optional_scalar(operand)?;
                if rep != Rep::Opt {
                    let never = matches!(op, MirOptionOp::IsNil(_));
                    let _ = value;
                    return Ok((
                        self.builder.ins().iconst(types::I8, i64::from(!never)),
                        Rep::Bool,
                    ));
                }
                let zero = self.builder.ins().iconst(types::I64, 0);
                let cc = if matches!(op, MirOptionOp::IsNil(_)) {
                    IntCC::Equal
                } else {
                    IntCC::NotEqual
                };
                Ok((self.builder.ins().icmp(cc, value, zero), Rep::Bool))
            }
            MirOptionOp::Unwrap { value, .. } => {
                let (handle, rep) = self.optional_scalar(value)?;
                if rep != Rep::Opt {
                    return Err(Decline::new("unwrap of a non-optional"));
                }
                // Open data normally carries the payload handle directly. Optional
                // JSON additionally boxes a null document to distinguish it from none.
                if result == Rep::Opt && self.unwrap_operand_is_open_data(value) {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    let absent = self.builder.ins().icmp(IntCC::Equal, handle, zero);
                    self.trap_if(absent, trap_text::UNWRAP_OF_NIHIL)?;
                    if self.unwrap_operand_is_optional_json(value) {
                        return Ok((self.optional_json_payload(handle)?, result));
                    }
                    return Ok((handle, result));
                }
                let bits = self
                    .call_runtime(&abi::OPT_BITS, &[handle])?
                    .ok_or_else(|| Decline::new("unwrap result"))?;
                Ok((self.element_value(bits, result), result))
            }
            MirOptionOp::Coalesce { value, fallback } => {
                let lhs = self.optional_scalar(value)?;
                let mut rhs = self.scalar(fallback)?;
                if rhs.1 == Rep::Opt
                    && self
                        .json_transfer_type(fallback)
                        .is_ok_and(|source| self.json_to_optional(source, ty))
                {
                    rhs.0 = self.wrap_optional_json(rhs.0)?;
                }
                let (picked, rep) = self.coalesce(lhs, rhs, result)?;
                if lhs.1 == Rep::Opt
                    && self.unwrap_operand_is_optional_json(value)
                    && matches!(
                        resolve(self.state.input.types, ty.semantic_id()),
                        Type::Primitive(Primitive::Json)
                    )
                {
                    return Ok((self.optional_json_payload(picked)?, rep));
                }
                Ok((picked, rep))
            }
            MirOptionOp::Chain { base, link } => self.option_chain(base, link),
        }
    }

    /// Whether an unwrap operand is an optional of open data, whose handle is the
    /// payload's own tagged nullable carrier rather than an outer option box.
    fn unwrap_operand_is_open_data(&self, operand: &MirOperand) -> bool {
        let ty = self.operand_type(operand).ok().or(match operand {
            MirOperand::Value(id) => self.cfg.value_ty(*id),
            _ => None,
        });
        ty.is_some_and(|source| {
            self.state
                .input
                .types
                .nullable_inner(source.semantic_id())
                .is_some_and(|inner| {
                    matches!(
                        resolve(self.state.input.types, inner),
                        Type::Primitive(Primitive::Json | Primitive::Value)
                    )
                })
        })
    }

    /// Type seen by an ordinary operand read (as opposed to an option probe).
    pub(super) fn json_transfer_type(&self, operand: &MirOperand) -> Lowered<MirType> {
        if let MirOperand::Place(place) = operand
            && place.projections.is_empty()
            && let super::MirPlaceBase::Local(id) = place.base
            && let Some(declared) = self.optional_reads.unwrap_target(id)
        {
            return Ok(declared);
        }
        self.operand_type(operand)
    }

    /// Whether a plain JSON document crosses into its nullable carrier.
    pub(super) fn json_to_optional(&self, source: MirType, target: MirType) -> bool {
        matches!(
            resolve(self.state.input.types, source.semantic_id()),
            Type::Primitive(Primitive::Json)
        ) && self
            .state
            .input
            .types
            .nullable_inner(target.semantic_id())
            .is_some_and(|inner| {
                matches!(
                    resolve(self.state.input.types, inner),
                    Type::Primitive(Primitive::Json)
                )
            })
    }

    /// A narrowed optional JSON must be present before its payload is read.
    pub(super) fn narrowed_optional_json(&mut self, value: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
        self.trap_if(absent, trap_text::UNWRAP_OF_NIHIL)?;
        self.optional_json_payload(value)
    }

    /// Encode only the null document; non-null documents already have live boxes.
    pub(super) fn wrap_optional_json(&mut self, value: Value) -> Lowered<Value> {
        let zero = self.builder.ins().iconst(types::I64, 0);
        let null = self.builder.ins().icmp(IntCC::Equal, value, zero);
        let present = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);
        self.builder
            .ins()
            .brif(null, present, &[], done, &[BlockArg::Value(value)]);
        self.builder.switch_to_block(present);
        let tag = self.builder.ins().iconst(types::I32, abi::TAG_OPT);
        let marker = self
            .call_runtime(&abi::OPT_SOME, &[tag, zero])?
            .ok_or_else(|| Decline::new("optional json null box"))?;
        self.builder.ins().jump(done, &[BlockArg::Value(marker)]);
        self.builder.switch_to_block(done);
        Ok(self.builder.block_params(done)[0])
    }

    /// Translate a boxed null back to the ordinary open-data null handle.
    pub(super) fn optional_json_payload(&mut self, handle: Value) -> Lowered<Value> {
        let tag = self.builder.ins().iconst(types::I32, abi::TAG_OPT);
        let nested = self
            .call_runtime(&abi::UNION_HAS_TAG, &[handle, tag])?
            .ok_or_else(|| Decline::new("optional json null tag"))?;
        let zero = self.builder.ins().iconst(types::I64, 0);
        let bits = self
            .call_runtime(&abi::OPT_BITS_OR, &[handle, zero])?
            .ok_or_else(|| Decline::new("optional json null payload"))?;
        let empty = self.builder.ins().icmp(IntCC::Equal, bits, zero);
        let is_null = self.builder.ins().band(nested, empty);
        Ok(self.builder.ins().select(is_null, zero, handle))
    }

    fn unwrap_operand_is_optional_json(&self, operand: &MirOperand) -> bool {
        let ty = self.operand_type(operand).ok().or(match operand {
            MirOperand::Value(id) => self.cfg.value_ty(*id),
            _ => None,
        });
        ty.and_then(|source| self.state.input.types.nullable_inner(source.semantic_id()))
            .is_some_and(|inner| {
                matches!(
                    resolve(self.state.input.types, inner),
                    Type::Primitive(Primitive::Json)
                )
            })
    }

    /// Read an option operation's operand: an optional parameter hands over its box.
    fn optional_scalar(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        let previous = self.optional_reads.enter_raw();
        let read = self.scalar(operand);
        self.optional_reads.restore(previous);
        read
    }

    /// Skip links on none; flatten optional results.
    pub(super) fn option_chain(
        &mut self,
        base: &MirOperand,
        link: &MirOptionChainLink,
    ) -> Lowered<(Value, Rep)> {
        if !matches!(
            link,
            MirOptionChainLink::Field(_) | MirOptionChainLink::Index(_)
        ) && !matches!(
            link,
            MirOptionChainLink::Call {
                callee: MirCallee::Value(_),
                ..
            } | MirOptionChainLink::Call {
                callee: MirCallee::Function(_),
                ..
            }
        ) && !matches!(
            link,
            MirOptionChainLink::Call {
                callee: MirCallee::Definition { type_args, .. },
                ..
            } if type_args.is_empty()
        ) {
            return Err(crate::lower::decline_not_yet!(
                "optional_chain_link",
                "optional chain link"
            ));
        }
        let (handle, rep) = self.optional_scalar(base)?;
        let base_ty = self.operand_type(base)?;
        if rep != Rep::Opt {
            let wrapped = self.chain_step(handle, base_ty, link)?;
            return Ok((wrapped, Rep::Opt));
        }
        if matches!(
            resolve(self.state.input.types, base_ty.semantic_id()),
            Type::Primitive(Primitive::None)
        ) {
            return Ok((self.builder.ins().iconst(types::I64, 0), Rep::Opt));
        }
        let Type::Option(inner) = resolve(self.state.input.types, base_ty.semantic_id()) else {
            return Err(Decline::new("chain of a non-optional"));
        };
        let inner = MirType::semantic(*inner);
        let done = self.builder.create_block();
        self.builder.append_block_param(done, types::I64);
        let present = self.builder.create_block();
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_none = self.builder.ins().icmp(IntCC::Equal, handle, zero);
        self.builder
            .ins()
            .brif(is_none, done, &[BlockArg::Value(zero)], present, &[]);
        self.builder.switch_to_block(present);
        let payload = self
            .call_runtime(&abi::OPT_BITS, &[handle])?
            .ok_or_else(|| Decline::new("chain base result"))?;
        let wrapped = self.chain_step(payload, inner, link)?;
        self.builder.ins().jump(done, &[BlockArg::Value(wrapped)]);
        self.builder.switch_to_block(done);
        Ok((self.builder.block_params(done)[0], Rep::Opt))
    }

    /// Apply a present-base link; optional list/map elements decline.
    fn chain_step(
        &mut self,
        payload: Value,
        inner: MirType,
        link: &MirOptionChainLink,
    ) -> Lowered<Value> {
        let inner_rep = rep_of(self.state.input.types, inner)?;
        Ok(match link {
            MirOptionChainLink::Field(name) => {
                if inner_rep != Rep::Record {
                    return Err(Decline::new("chain field of a non-genus"));
                }
                let (position, field_ty) = self.field_slot(inner, *name)?;
                let field_rep = rep_of(self.state.input.types, field_ty)?;
                let position = self.builder.ins().iconst(
                    types::I64,
                    i64::try_from(position).map_err(|_| Decline::new("field index"))?,
                );
                let bits = self
                    .call_runtime(&abi::RECORD_GET, &[payload, position])?
                    .ok_or_else(|| Decline::new("chain field result"))?;
                let value = self.element_value(bits, field_rep);
                self.coerce(value, field_rep, Rep::Opt)?
            }
            MirOptionChainLink::Index(index) if inner_rep == Rep::Map => {
                let (key_ty, value_ty) = self.map_types(inner)?;
                if rep_of(self.state.input.types, value_ty)? == Rep::Opt {
                    return Err(Decline::new("chain index of an optional value"));
                }
                let (key, key_rep) = self.element_operand(index, key_ty)?;
                let tag = self.cell_tag_value(key_rep, key_ty)?;
                let key = self.element_bits_unpinned(key, key_rep)?;
                self.call_runtime(&abi::MAP_GET_OPT, &[payload, tag, key])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            MirOptionChainLink::Index(index) if inner_rep == Rep::List => {
                let element = self.element_type(inner)?;
                if rep_of(self.state.input.types, element)? == Rep::Opt {
                    return Err(Decline::new("chain index of an optional element"));
                }
                let (index_val, index_rep) = self.scalar(index)?;
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                self.call_runtime(&abi::LIST_GET_OPT, &[payload, index])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            MirOptionChainLink::Index(index) if inner_rep == Rep::PackedBytes => {
                let (index_val, index_rep) = self.scalar(index)?;
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                self.call_runtime(&abi::PACKED_BYTE_LIST_GET_OPT, &[payload, index])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            // Keep argument reads/calls on the present edge; do not evaluate them on none.
            MirOptionChainLink::Call {
                callee: MirCallee::Value(_),
                args,
            } if inner_rep == Rep::Func => {
                let (result, second, result_rep) = self
                    .indirect_call_value(payload, inner, args)?
                    .ok_or_else(|| Decline::new("chain call result"))?;
                if second.is_some() || result_rep == Rep::ByteRef {
                    return Err(Decline::new("byte-list carrier in option chain"));
                }
                self.coerce(result, result_rep, Rep::Opt)?
            }
            MirOptionChainLink::Call { callee, args }
                if matches!(callee, MirCallee::Function(_))
                    || matches!(
                        callee,
                        MirCallee::Definition { type_args, .. } if type_args.is_empty()
                    ) =>
            {
                let (result, result_rep) = self
                    .direct_call_value(callee, args)?
                    .ok_or_else(|| Decline::new("chain call result"))?;
                self.coerce(result, result_rep, Rep::Opt)?
            }
            _ => {
                return Err(crate::lower::decline_not_yet!(
                    "optional_chain_link",
                    "optional chain link"
                ));
            }
        })
    }

    /// Allocate a tagged present box, storing fixed-width wide payloads directly inside
    /// optional-owned inline storage (`OPT_SOME_WIDE`) rather than calling `WIDE_LIMBS_BOX`.
    fn wrap_some_with_tag(&mut self, tag: Value, value: Value, rep: Rep) -> Lowered<Value> {
        if let Some(bits) = super::wide_limbs::wide_rep_bits(rep) {
            let bits_val = self.builder.ins().iconst(types::I32, i64::from(bits));
            return self
                .call_runtime(&abi::OPT_SOME_WIDE, &[tag, value, bits_val])?
                .ok_or_else(|| Decline::new("optional wide box result"));
        }
        let bits = self.element_bits(value, rep)?;
        self.call_runtime(&abi::OPT_SOME, &[tag, bits])?
            .ok_or_else(|| Decline::new("optional box result"))
    }

    /// Allocate a tagged present box preserving type-specific cell tags (e.g. `TAG_U64`).
    pub(super) fn wrap_some_typed(
        &mut self,
        value: Value,
        rep: Rep,
        ty: MirType,
    ) -> Lowered<Value> {
        let tag = self.cell_tag_value(rep, ty)?;
        self.wrap_some_with_tag(tag, value, rep)
    }

    /// Derive the cell tag for a boxed constant operand, keeping `TAG_U64` on unsigned literals,
    /// narrowing optional-inner tags, and preserving explicit source or unambiguous union member tags.
    fn constant_box_tag(
        &self,
        constant: &MirConstant,
        rep: Rep,
        source_ty: Option<MirType>,
        expected_opt_ty: Option<MirType>,
    ) -> Lowered<i64> {
        if matches!(constant, MirConstant::UInt(_)) {
            return Ok(abi::TAG_U64);
        }
        let table = self.state.input.types;
        if let Some(opt_ty) = expected_opt_ty
            && let Some(inner) = table.nullable_inner(opt_ty.semantic_id())
        {
            return Self::cell_tag(table, rep, MirType::semantic(inner));
        }
        if let Some(source_ty) = source_ty
            && !matches!(
                resolve(table, source_ty.semantic_id()),
                Type::Union(_) | Type::Option(_)
            )
        {
            return Self::cell_tag(table, rep, source_ty);
        }
        if let Some(opt_ty) = expected_opt_ty
            && let Type::Union(members) = resolve(table, opt_ty.semantic_id())
        {
            let mut unique_tag = None;
            let mut ambiguous = false;
            for &member in members {
                let member_ty = MirType::semantic(member);
                if rep_of(table, member_ty).ok() == Some(rep) {
                    let tag = Self::cell_tag(table, rep, member_ty)?;
                    if let Some(prev) = unique_tag {
                        if prev != tag {
                            ambiguous = true;
                            break;
                        }
                    } else {
                        unique_tag = Some(tag);
                    }
                }
            }
            if !ambiguous && let Some(tag) = unique_tag {
                return Ok(tag);
            }
        }
        Self::element_tag(rep)
    }

    /// Box an operand into an optional or union cell using its exact semantic or constant tag.
    pub(super) fn wrap_some_operand(
        &mut self,
        operand: &MirOperand,
        value: Value,
        rep: Rep,
        source_ty: Option<MirType>,
        expected_opt_ty: Option<MirType>,
    ) -> Lowered<Value> {
        match operand {
            MirOperand::Place(_) | MirOperand::Temp(_) => {
                let ty = self.operand_type(operand)?;
                self.wrap_some_typed(value, rep, ty)
            }
            MirOperand::Value(id) => {
                let ty = self
                    .cfg
                    .value_ty(*id)
                    .ok_or_else(|| Decline::new("optional box value type unknown"))?;
                self.wrap_some_typed(value, rep, ty)
            }
            MirOperand::Constant(constant) => {
                let tag = self.constant_box_tag(constant, rep, source_ty, expected_opt_ty)?;
                let tag = self.builder.ins().iconst(types::I32, tag);
                self.wrap_some_with_tag(tag, value, rep)
            }
        }
    }

    /// Allocate a tagged present box; unit payloads decline.
    pub(super) fn wrap_some(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(rep)?);
        self.wrap_some_with_tag(tag, value, rep)
    }

    /// Bridge carriers/numeric handles/optional boxes; none unwrapping traps.
    pub(super) fn coerce(&mut self, value: Value, have: Rep, want: Rep) -> Lowered<Value> {
        if have == Rep::ByteRef || want == Rep::ByteRef {
            return Err(Decline::new("byte-list carrier in scalar coercion"));
        }
        if have == want {
            Ok(value)
        } else if have == Rep::Int && want == Rep::Float {
            Ok(self.builder.ins().fcvt_from_sint(types::F64, value))
        } else if matches!(
            (have, want),
            (Rep::Int, Rep::Bits(BitsWidth::B8)) | (Rep::Bits(BitsWidth::B8), Rep::Int)
        ) {
            let mask = self.builder.ins().iconst(types::I64, 0xff);
            Ok(self.builder.ins().band(value, mask))
        } else if have == Rep::Int && want == Rep::Dec {
            self.decimal_operand(value, have, true)
        } else if have == Rep::Int && want == Rep::Inf {
            self.inf_operand(value, have)
        } else if matches!(have, Rep::WideInt(_)) && want == Rep::Inf {
            self.inf_operand(value, have)
        } else if let Rep::WideInt(w) = want
            && matches!(have, Rep::Int | Rep::Inf | Rep::WideInt(_))
        {
            let bits = w
                .int_bit_width()
                .ok_or_else(|| Decline::new("wide integer coercion width missing"))?;
            self.wide_limbs_operand(value, have, bits, w.is_signed_int(), false)
        } else if let Rep::Bits(w) = want
            && w.is_wide()
            && matches!(have, Rep::Int | Rep::Inf | Rep::Bits(_))
        {
            self.wide_limbs_operand(value, have, w.bits_u16(), false, true)
        } else if want == Rep::Opt && have != Rep::Unit {
            self.wrap_some(value, have)
        } else if have == Rep::Opt && want != Rep::Unit {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
            self.trap_if(absent, trap_text::OPTION_NONE_REQUIRED)?;
            let bits = self
                .call_runtime(&abi::OPT_BITS, &[value])?
                .ok_or_else(|| Decline::new("unwrap result"))?;
            Ok(self.element_value(bits, want))
        } else {
            Err(Decline::new(format!(
                "representation mismatch {have:?} to {want:?}"
            )))
        }
    }
}
