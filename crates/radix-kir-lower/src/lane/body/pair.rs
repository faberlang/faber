//! Scalar float pairs are kept in lane-local registers, not device memory.

use super::{Body, Slot, Val};
use crate::LowerError;
use crate::lane::types::{Carrier, carrier, internal, not_yet};
use radix_kir::build::expr;
use radix_kir::ir::MathFn;
use radix_kir::{Expr, Stmt, VarId};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirConstant, MirOperand, MirPlace,
    MirProjection, MirType, MirValue, MirValueKind,
};

impl Body<'_> {
    pub(super) fn pair_member_type(&self, ty: MirType) -> Option<MirType> {
        self.types()
            .binary_float_pair_member(ty.semantic_id())
            .map(MirType::semantic)
    }

    fn pair_slots(&mut self, slot: Slot, ty: MirType) -> Result<([VarId; 2], Carrier), LowerError> {
        let c = carrier(
            self.types(),
            self.pair_member_type(ty)
                .ok_or_else(|| internal("float pair type"))?,
        )?;
        let vars = if let Some(vars) = self.pairs.get(&slot) {
            *vars
        } else {
            let vars = [self.declare_var(c), self.declare_var(c)];
            self.pairs.insert(slot, vars);
            vars
        };
        Ok((vars, c))
    }

    pub(super) fn read_pair_member(&mut self, place: &MirPlace) -> Result<Option<Val>, LowerError> {
        if place.projections.is_empty() {
            return Ok(None);
        }
        let (slot, ty) = self.slot_of(place)?;
        if self.pair_member_type(ty).is_none() {
            return Ok(None);
        }
        let [MirProjection::Index(index) | MirProjection::ProvenIndex(index)] =
            place.projections.as_slice()
        else {
            return Err(not_yet("a projection of a scalar float pair"));
        };
        let lane = match index {
            MirOperand::Constant(MirConstant::Int(0) | MirConstant::UInt(0)) => 0,
            MirOperand::Constant(MirConstant::Int(1) | MirConstant::UInt(1)) => 1,
            _ => return Err(not_yet("a non-literal pair member")),
        };
        let (vars, carrier) = self.pair_slots(slot, ty)?;
        Ok(Some(Val {
            expr: Expr::Var(vars[lane]),
            carrier,
        }))
    }

    fn store_pair(&mut self, place: &MirPlace, values: [Val; 2]) -> Result<(), LowerError> {
        if !place.projections.is_empty() {
            return Err(not_yet("a projected pair destination"));
        }
        let (slot, ty) = self.slot_of(place)?;
        let (vars, carrier) = self.pair_slots(slot, ty)?;
        for (var, value) in vars.into_iter().zip(values) {
            let value = self.coerce(value, carrier)?;
            self.push(Stmt::Assign { var, value });
        }
        Ok(())
    }

    pub(super) fn copy_pair(
        &mut self,
        dest: &MirPlace,
        value: &MirValue,
    ) -> Result<(), LowerError> {
        let source = match &value.kind {
            MirValueKind::Operand(MirOperand::Place(place)) if place.projections.is_empty() => {
                place.clone()
            }
            MirValueKind::Operand(MirOperand::Temp(temp)) => MirPlace::temp(*temp),
            _ => return Err(not_yet("a scalar float pair copy from a non-slot")),
        };
        let (slot, ty) = self.slot_of(&source)?;
        let (vars, carrier) = self.pair_slots(slot, ty)?;
        self.store_pair(
            dest,
            vars.map(|var| Val {
                expr: Expr::Var(var),
                carrier,
            }),
        )
    }

    pub(super) fn construct_pair(
        &mut self,
        dest: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Result<(), LowerError> {
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(internal("float pair fields"));
        };
        let [
            MirAggregateItem::Operand(sine),
            MirAggregateItem::Operand(cosine),
        ] = items.as_slice()
        else {
            return Err(internal("float pair members"));
        };
        let ty = self
            .pair_member_type(aggregate.ty)
            .ok_or_else(|| internal("float pair type"))?;
        let carrier = carrier(self.types(), ty)?;
        let sine = self.operand(sine, Some(carrier))?;
        let cosine = self.operand(cosine, Some(carrier))?;
        let sine = self.round_result(sine, ty)?;
        let cosine = self.round_result(cosine, ty)?;
        self.store_pair(dest, [sine, cosine])
    }

    pub(super) fn scalar_sincos(
        &mut self,
        dest: &MirPlace,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(internal("sincos arity"));
        };
        let (_, ty) = self.slot_of(dest)?;
        let member = self
            .pair_member_type(ty)
            .ok_or_else(|| internal("sincos result type"))?;
        let c = carrier(self.types(), member)?;
        let value = self.operand(arg, Some(c))?;
        let value = self.coerce(value, c)?;
        let var = self.fresh();
        self.push(Stmt::Let {
            var,
            value: expr::math1(MathFn::SinCos, value),
        });
        let part = |lane| Val {
            expr: expr::extract(Expr::Var(var), lane),
            carrier: c,
        };
        let sine = self.round_result(part(0), member)?;
        let cosine = self.round_result(part(1), member)?;
        self.store_pair(dest, [sine, cosine])
    }
}
