//! Scalar replacement of block-local value aggregates. Components remain ordinary SSA
//! values; no heap allocation, boxing, or interpreter callback is needed. Values crossing
//! MIR block boundaries deliberately decline until aggregate phi lowering is available.

use super::{
    Carrier, InstBuilder, IntCC, KernelLowerer, MirConstant, MirOperand, MirPlace, MirProjection,
    MirStatementKind, MirType, MirValue, MirValueKind, NumericWidth, Primitive, Scalar,
    SemanticType, Symbol, Value, carrier_of, operand_slot, owned_binding, types,
};

#[derive(Clone)]
pub(super) struct AggregateValue {
    block: usize,
    fields: Vec<(Option<Symbol>, Scalar)>,
}

impl KernelLowerer<'_, '_> {
    pub(super) fn aggregate_operand(&self, operand: &MirOperand) -> Option<&AggregateValue> {
        self.aggregates
            .get(&operand_slot(operand)?)
            .filter(|value| value.block == self.current_statement.0)
    }

    pub(super) fn text_operand(&self, operand: &MirOperand) -> Option<Symbol> {
        match operand {
            MirOperand::Constant(MirConstant::String(symbol) | MirConstant::Ascii(symbol)) => {
                Some(*symbol)
            }
            other => self.text_values.get(&operand_slot(other)?).copied(),
        }
    }

    pub(super) fn lower_aggregate(
        &mut self,
        destination: &MirPlace,
        aggregate: &radix_mir_core::MirAggregate,
    ) -> Result<(), String> {
        use radix_mir_core::{MirAggregateFields, MirAggregateItem, MirAggregateKind};
        if !destination.projections.is_empty() {
            return Err("kernel aggregate destination projection".to_owned());
        }
        let mut fields = Vec::new();
        match (&aggregate.kind, &aggregate.fields) {
            (
                MirAggregateKind::Vector | MirAggregateKind::Array,
                MirAggregateFields::Ordered(items),
            ) => {
                let element = match self.types.get(aggregate.ty.semantic_id()) {
                    SemanticType::Vector(element, _)
                    | SemanticType::Array(element)
                    | SemanticType::BoundedArray { element, .. } => {
                        Some(MirType::semantic(*element))
                    }
                    _ => None,
                };
                for item in items {
                    let MirAggregateItem::Operand(operand) = item else {
                        return Err("kernel aggregate spread".to_owned());
                    };
                    let (value, carrier) = self.eval_operand(operand)?;
                    let scalar = if let Some(element) = element {
                        self.aggregate_scalar(value, carrier, element)?
                    } else {
                        (value, carrier)
                    };
                    fields.push((None, scalar));
                }
            }
            (MirAggregateKind::Struct(def), MirAggregateFields::Named(items)) => {
                for item in items {
                    let ty = self
                        .struct_fields
                        .get(def)
                        .and_then(|schema| schema.get(&item.name))
                        .copied()
                        .ok_or("kernel aggregate field schema")?;
                    let (value, carrier) = self.eval_operand(&item.value)?;
                    fields.push((Some(item.name), self.aggregate_scalar(value, carrier, ty)?));
                }
            }
            _ => return Err("kernel aggregate construction kind".to_owned()),
        }
        self.aggregates.insert(
            Self::slot_key(destination),
            AggregateValue {
                block: self.current_statement.0,
                fields,
            },
        );
        Ok(())
    }

    /// Aggregate cells are stores too: retain float rounding and integer width policy
    /// before a later projection can widen the value again.
    fn aggregate_scalar(
        &mut self,
        value: Value,
        carrier: Carrier,
        ty: MirType,
    ) -> Result<Scalar, String> {
        let want = carrier_of(self.types, ty)?;
        let value = self.coerce(value, carrier, want)?;
        let value = match self.types.get(ty.semantic_id()) {
            SemanticType::SizedNumeric(Primitive::Int, NumericWidth::D64)
            | SemanticType::SaturatingWord(_)
            | SemanticType::PolicyFloat(_, _) => {
                return Err("kernel aggregate element store policy".to_owned());
            }
            SemanticType::SizedNumeric(Primitive::Int, width)
                if matches!(
                    width,
                    NumericWidth::I8
                        | NumericWidth::I16
                        | NumericWidth::I32
                        | NumericWidth::U8
                        | NumericWidth::U16
                        | NumericWidth::U32
                ) =>
            {
                let (low, high) = width
                    .integer_range()
                    .ok_or("kernel aggregate integer width")?;
                let low = i64::try_from(low).map_err(|_| "kernel aggregate integer lower bound")?;
                let high =
                    i64::try_from(high).map_err(|_| "kernel aggregate integer upper bound")?;
                let below = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedLessThan, value, low);
                let above = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThan, value, high);
                let failed = self.builder.ins().bor(below, above);
                self.branch_if(failed, self.fatal_arithmetic);
                value
            }
            _ => self.reduce_wrapping_store(value, ty),
        };
        Ok((value, want))
    }

    pub(super) fn eval_aggregate_projection(&mut self, place: &MirPlace) -> Result<Scalar, String> {
        let aggregate = self
            .aggregates
            .get(&Self::slot_key(place))
            .cloned()
            .ok_or("kernel aggregate base")?;
        if aggregate.block != self.current_statement.0 {
            return Err("kernel aggregate crosses a control-flow boundary".to_owned());
        }
        let [projection] = place.projections.as_slice() else {
            return Err("kernel nested aggregate projection".to_owned());
        };
        match projection {
            MirProjection::Field(field) => aggregate
                .fields
                .iter()
                .find(|(name, _)| *name == Some(*field))
                .map(|(_, scalar)| *scalar)
                .ok_or_else(|| "kernel aggregate field".to_owned()),
            MirProjection::VectorLane(lane) => aggregate
                .fields
                .get(usize::from(*lane))
                .map(|(_, scalar)| *scalar)
                .ok_or_else(|| "kernel vector lane".to_owned()),
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                let index = self.eval_int_operand(operand)?;
                let count =
                    i64::try_from(aggregate.fields.len()).map_err(|_| "kernel aggregate length")?;
                let total = self.builder.ins().iconst(types::I64, count);
                self.bounds_guard(index, total);
                let Some((_, (mut result, carrier))) = aggregate.fields.first().copied() else {
                    return Err("kernel empty aggregate read".to_owned());
                };
                for (i, (_, (value, field_carrier))) in aggregate.fields.iter().enumerate().skip(1)
                {
                    if carrier != *field_carrier {
                        return Err("kernel indexed heterogeneous aggregate".to_owned());
                    }
                    let selected = self.builder.ins().icmp_imm_u(
                        IntCC::Equal,
                        index,
                        i64::try_from(i).map_err(|_| "kernel aggregate index")?,
                    );
                    result = self.builder.ins().select(selected, *value, result);
                }
                Ok((result, carrier))
            }
            _ => Err("kernel aggregate projection".to_owned()),
        }
    }

    pub(super) fn lower_present_tensor_get(
        &mut self,
        destination: Option<&MirPlace>,
        args: &[MirOperand],
    ) -> Result<(), String> {
        let destination = destination.ok_or("kernel tensor read destination")?;
        let [MirOperand::Place(source), coordinates] = args else {
            return Err("kernel tensor read operands".to_owned());
        };
        let source = self
            .tensor_binding_of(source)
            .map(owned_binding)
            .ok_or("kernel tensor read source")?;
        self.require_unchanged_snapshot(&source)?;
        let coordinates = self
            .aggregate_operand(coordinates)
            .cloned()
            .ok_or("kernel tensor read coordinates")?;
        if coordinates.fields.len() != source.extent_args.len() {
            return Err("kernel tensor read rank".to_owned());
        }
        // This representation is only for the producer-proven unwrap form. A general optional
        // read needs a presence flag, not a scalar masquerading as an option.
        let mut uses = 0;
        for statement in self
            .function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
        {
            if let MirStatementKind::Assign {
                value:
                    MirValue {
                        kind:
                            MirValueKind::Option(radix_mir_core::MirOptionOp::Unwrap {
                                value,
                                mode: radix_mir_core::MirOptionUnwrapMode::Assume,
                            }),
                        ..
                    },
                ..
            } = &statement.kind
                && operand_slot(value) == Some(Self::slot_key(destination))
            {
                uses += 1;
            }
        }
        if uses != 1 {
            return Err("kernel tensor read requires one proven unwrap".to_owned());
        }
        let mut linear = self.builder.ins().iconst(types::I64, 0);
        for ((_, (coordinate, carrier)), extent) in
            coordinates.fields.iter().zip(&source.extent_args)
        {
            if *carrier != Carrier::Int {
                return Err("kernel tensor coordinate carrier".to_owned());
            }
            let extent = self.load_u32_binding(*extent);
            let extent = self.builder.ins().uextend(types::I64, extent);
            self.bounds_guard(*coordinate, extent);
            let row = self.builder.ins().imul(linear, extent);
            linear = self.builder.ins().iadd(row, *coordinate);
        }
        let value = self.load_tensor_cell(&source, linear);
        self.present_reads
            .insert(Self::slot_key(destination), value);
        Ok(())
    }
}
