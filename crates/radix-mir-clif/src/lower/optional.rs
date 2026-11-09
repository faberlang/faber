use super::{
    BlockArg, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirCallee, MirOperand,
    MirOptionChainLink, MirOptionOp, MirPlaceBase, MirType, Primitive, Rep, Slot, Type, Value, abi,
    rep_of, resolve, types,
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
        let fallback = self.element_bits(rhs.0, rhs.1);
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
                Ok((self.wrap_some(value, rep)?, Rep::Opt))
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
                let bits = self
                    .call_runtime(&abi::OPT_BITS, &[handle])?
                    .ok_or_else(|| Decline::new("unwrap result"))?;
                Ok((self.element_value(bits, result), result))
            }
            MirOptionOp::Coalesce { value, fallback } => {
                let lhs = self.optional_scalar(value)?;
                let rhs = self.scalar(fallback)?;
                self.coalesce(lhs, rhs, result)
            }
            MirOptionOp::Chain { base, link } => self.option_chain(base, link),
        }
    }

    /// Read an option operation's operand: an optional parameter hands over its box.
    fn optional_scalar(&mut self, operand: &MirOperand) -> Lowered<(Value, Rep)> {
        let previous = std::mem::replace(&mut self.raw_optional_read, true);
        let read = self.scalar(operand);
        self.raw_optional_read = previous;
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
            MirOptionChainLink::Field(_)
                | MirOptionChainLink::Index(_)
                | MirOptionChainLink::Call {
                    callee: MirCallee::Value(_),
                    ..
                }
        ) {
            return Err(Decline::new("optional chain link"));
        }
        let (handle, rep) = self.optional_scalar(base)?;
        let base_ty = self.operand_type(base)?;
        if rep != Rep::Opt {
            let wrapped = self.chain_step(handle, base_ty, link)?;
            return Ok((wrapped, Rep::Opt));
        }
        if matches!(
            resolve(self.state.input.types, base_ty.semantic_id()),
            Type::Primitive(Primitive::Nihil)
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
                let key = self.element_bits(key, key_rep);
                self.call_runtime(&abi::MAP_GET_OPT, &[payload, tag, key])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            MirOptionChainLink::Index(index) if inner_rep == Rep::List => {
                let element = self.element_type(inner)?;
                if rep_of(self.state.input.types, element)? == Rep::Opt {
                    return Err(Decline::new("chain index of an optional element"));
                }
                let (index, index_rep) = self.scalar(index)?;
                if index_rep != Rep::Int {
                    return Err(Decline::new("list index representation"));
                }
                self.call_runtime(&abi::LIST_GET_OPT, &[payload, index])?
                    .ok_or_else(|| Decline::new("chain index result"))?
            }
            // Keep argument reads/calls on the present edge; do not evaluate them on none.
            MirOptionChainLink::Call {
                callee: MirCallee::Value(_),
                args,
            } if inner_rep == Rep::Func => {
                let (result, result_rep) = self
                    .indirect_call_value(payload, inner, args)?
                    .ok_or_else(|| Decline::new("chain call result"))?;
                self.coerce(result, result_rep, Rep::Opt)?
            }
            _ => return Err(Decline::new("optional chain link")),
        })
    }

    /// Read storage/constants/prior values; unit gives `None`.
    pub(super) fn operand(&mut self, operand: &MirOperand) -> Lowered<(Option<Value>, Rep)> {
        match operand {
            MirOperand::Constant(constant) => self.constant(constant),
            MirOperand::Place(place) if !place.projections.is_empty() => {
                let (value, rep) = self.read_projected(place)?;
                Ok((Some(value), rep))
            }
            MirOperand::Place(place) => {
                let (variable, rep) = self.place_slot(place)?;
                if rep == Rep::Unit {
                    return Ok((None, Rep::Unit));
                }
                let value = self.builder.use_var(variable);
                // EDGE: MIR types an optional parameter's local by its plain declared type and
                // reads it as that type once narrowed; the slot holds the box, so an ordinary
                // read unwraps it (none traps, as using none as a value does in the runner).
                // Option operations read the box itself.
                if let MirPlaceBase::Local(id) = place.base
                    && !self.raw_optional_read
                    && let Some(declared) = self.optional_param_locals.get(&id).copied()
                {
                    let want = rep_of(self.state.input.types, declared)?;
                    return Ok((Some(self.coerce(value, rep, want)?), want));
                }
                Ok((Some(value), rep))
            }
            MirOperand::Temp(id) => {
                let (variable, rep) = self.slot(Slot::Temp(*id))?;
                if rep == Rep::Unit {
                    return Ok((None, Rep::Unit));
                }
                Ok((Some(self.builder.use_var(variable)), rep))
            }
            MirOperand::Value(id) => self
                .values
                .get(id)
                .copied()
                .ok_or_else(|| Decline::new("value used before definition")),
        }
    }
    /// Allocate a tagged present box; unit payloads decline.
    pub(super) fn wrap_some(&mut self, value: Value, rep: Rep) -> Lowered<Value> {
        let tag = self
            .builder
            .ins()
            .iconst(types::I32, Self::element_tag(rep)?);
        let bits = self.element_bits(value, rep);
        self.call_runtime(&abi::OPT_SOME, &[tag, bits])?
            .ok_or_else(|| Decline::new("optional box result"))
    }

    /// Bridge carriers/numeric handles/optional boxes; none unwrapping traps.
    pub(super) fn coerce(&mut self, value: Value, have: Rep, want: Rep) -> Lowered<Value> {
        if have == want
            || matches!(
                (have, want),
                (Rep::Text, Rep::Char) | (Rep::Char, Rep::Text)
            )
        {
            Ok(value)
        } else if have == Rep::Int && want == Rep::Dec {
            self.decimal_operand(value, have, true)
        } else if have == Rep::Int && want == Rep::Inf {
            self.inf_operand(value, have)
        } else if want == Rep::Opt && have != Rep::Unit {
            self.wrap_some(value, have)
        } else if have == Rep::Opt && want != Rep::Unit {
            let zero = self.builder.ins().iconst(types::I64, 0);
            let absent = self.builder.ins().icmp(IntCC::Equal, value, zero);
            self.trap_if(absent, "none where a value is required")?;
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
