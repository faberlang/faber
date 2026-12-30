//! Record values in a lane kernel body: scalarized, one KIR variable per
//! scalar field.
//!
//! A record local or temporary (a class value built in the lane) has no KIR
//! type of its own. It is held as one variable per scalar leaf, keyed by the
//! slot and the field path (`outer.inner.x` is the path `[inner, x]`), declared
//! at the top of the kernel like every other slot. Under that rule:
//!
//! * a field read or write is a read or write of the leaf's variable;
//! * a construction assigns each named field (a nested record field is copied
//!   leaf by leaf);
//! * a whole-record copy between two record places copies every leaf.
//!
//! A leaf takes the rules of a slot of the field's type: an integer field is an
//! exact `i64` or `u64`, a modular field reduces when stored, and nothing else
//! clamps or traps.
//!
//! A vector field is one leaf per lane, keyed by the field's path and the lane,
//! and is the same storage a vector slot has ([`super::vector`]): a whole-vector
//! read or store, and a read or store of one lane, reach the lane leaves
//! through [`Body::record_vector_field`].
//!
//! # Refused, by name
//!
//! A field whose type is not a scalar or a vector of a literal width (`d64`, a
//! list, a nullable, a vector whose width is not a literal one to four: a
//! generic kernel is specialized to concrete widths first, so a size parameter
//! never reaches here), a recursive record, a construction that omits a field, a
//! construction of any other aggregate, a record that is copied out of a `mut`
//! local (the copy would stand in for a shared value that can still change), and
//! a record used whole as an operand of arithmetic. A record kernel *parameter*
//! (a genus argument) arrives as one packed record parameter whose nested class
//! fields flatten into one leaf each, read at their absolute byte offsets into
//! the leaves of a record local before the body starts
//! ([`Body::record_prologue`]); a tensor of records is projected by
//! [`super::super`] and refused there.

use super::state::LeafKey;
use super::{Body, Carrier, Slot, Val, impossible, internal, not_yet};
use crate::LowerError;
use crate::lane::types::{VectorShape, vector_shape};
use radix_kir::Stmt;
use radix_lexer::Symbol;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirOperand, MirPlace, MirPlaceBase,
    MirProjection, MirType, MirValue, MirValueKind,
};

use super::super::types::carrier;

/// The deepest record nesting the lowering follows.
const MAX_DEPTH: usize = 8;

/// A scalar leaf of a record: the field path, the lane when the field is a
/// vector, and the scalar type (the lane type for a lane).
type Leaf = (Vec<Symbol>, Option<u8>, MirType);

/// One scalarized field carried across an inline call boundary.
#[derive(Clone)]
pub(super) struct InlineRecordLeaf {
    path: Vec<Symbol>,
    lane: Option<u8>,
    ty: MirType,
    pub(super) var: radix_kir::VarId,
    pub(super) carrier: Carrier,
}

#[derive(Clone)]
pub(super) struct InlineRecordValue {
    path: Vec<Symbol>,
    lane: Option<u8>,
    ty: MirType,
    value: Val,
}

impl InlineRecordLeaf {
    pub(super) fn value(self) -> InlineRecordValue {
        InlineRecordValue {
            path: self.path,
            lane: self.lane,
            ty: self.ty,
            value: Val {
                expr: radix_kir::Expr::Var(self.var),
                carrier: self.carrier,
            },
        }
    }
}

/// A place inside a record slot: the slot, the field path, and the type found
/// at the path (a record type when the place is a whole record, a vector type
/// for a vector field).
pub(super) struct RecordPlace {
    slot: Slot,
    path: Vec<Symbol>,
    pub(super) ty: MirType,
}

impl Body<'_> {
    /// Allocate typed return slots for an inline record result.
    pub(super) fn inline_record_result(
        &mut self,
        ty: MirType,
    ) -> Result<Vec<InlineRecordLeaf>, LowerError> {
        let leaves = self.leaves(ty)?;
        if leaves.is_empty() {
            return Err(not_yet("an empty record result"));
        }
        leaves
            .into_iter()
            .map(|(path, lane, ty)| {
                let carrier = self.leaf_carrier(ty)?;
                if carrier.is_decimal() {
                    return Err(not_yet("a decimal record result"));
                }
                Ok(InlineRecordLeaf {
                    path,
                    lane,
                    ty,
                    var: self.declare_var(carrier),
                    carrier,
                })
            })
            .collect()
    }

    pub(super) fn return_inline_record(
        &mut self,
        operand: &MirOperand,
        ty: MirType,
        leaves: &[InlineRecordLeaf],
    ) -> Result<(), LowerError> {
        let place = match operand {
            MirOperand::Place(place) => place.clone(),
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            _ => return Err(not_yet("a record result not held in a place")),
        };
        let source = self
            .record_place(&place)?
            .ok_or_else(|| internal("a record result not held in a record"))?;
        if source.ty != ty {
            return Err(internal("a record result of another type"));
        }
        for leaf in leaves {
            let path: Vec<_> = source.path.iter().chain(&leaf.path).copied().collect();
            let (var, _) = self.leaf_var(source.slot, &path, leaf.lane, leaf.ty)?;
            self.push(Stmt::Assign {
                var: leaf.var,
                value: radix_kir::Expr::Var(var),
            });
        }
        Ok(())
    }

    pub(super) fn read_inline_record(
        &mut self,
        operand: &MirOperand,
        ty: MirType,
    ) -> Result<Vec<InlineRecordValue>, LowerError> {
        let place = match operand {
            MirOperand::Place(place) => place.clone(),
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            _ => return Err(not_yet("a record argument not held in a place")),
        };
        let source = self
            .record_place(&place)?
            .ok_or_else(|| not_yet("a record argument not held in a record"))?;
        if source.ty != ty {
            return Err(internal("a record argument of another type"));
        }
        let mut values = Vec::new();
        for (path, lane, ty) in self.leaves(ty)? {
            let source_path: Vec<_> = source.path.iter().chain(&path).copied().collect();
            let (var, carrier) = self.leaf_var(source.slot, &source_path, lane, ty)?;
            let value = self.bind(Val {
                expr: radix_kir::Expr::Var(var),
                carrier,
            });
            values.push(InlineRecordValue {
                path,
                lane,
                ty,
                value,
            });
        }
        Ok(values)
    }

    pub(super) fn store_inline_record(
        &mut self,
        place: &MirPlace,
        ty: MirType,
        leaves: Vec<InlineRecordValue>,
    ) -> Result<(), LowerError> {
        let destination = self
            .record_place(place)?
            .ok_or_else(|| not_yet("a record result stored outside a local"))?;
        if destination.ty != ty {
            return Err(internal("a record result stored into another type"));
        }
        for leaf in leaves {
            let path: Vec<_> = destination.path.iter().chain(&leaf.path).copied().collect();
            self.store_leaf(destination.slot, &path, leaf.lane, leaf.ty, leaf.value)?;
        }
        Ok(())
    }

    /// Resolve a non-mapping concrete space domain for a `Type::Point(space_ref)`.
    fn point_domain(&self, ty: MirType) -> Option<radix_types::SpaceDomainSpec> {
        let types = self.types();
        let id = super::super::types::resolve(types, ty);
        let radix_types::Type::Point(space_ref) = types.get(id) else {
            return None;
        };
        if radix_types::space_mapping::is_mapping_ref(space_ref, types) {
            return None;
        }
        types
            .resolve_space_ref_domain_readonly(space_ref)
            .ok()
            .flatten()
    }

    /// Whether `ty` is a record (a nominal struct or a concrete non-mapping space point).
    pub(super) fn is_record(&self, ty: MirType) -> bool {
        radix_mir::class_param::struct_def_of_type(ty, self.kernel().context).is_some()
            || self.point_domain(ty).is_some()
    }

    /// The type of field `name` of record type `record`.
    fn field_type(&self, record: MirType, name: Symbol) -> Result<MirType, LowerError> {
        let context = self.kernel().context;
        if let Some(applied) = radix_mir::class_param::applied_class_of_type(record, context) {
            return radix_mir::class_param::applied_class_field_type(applied, name, context)
                .ok_or_else(|| internal("a field the record does not declare"));
        }
        if let Some(domain) = self.point_domain(record) {
            return domain
                .axis(name)
                .map(|axis| MirType::semantic(axis.ty))
                .ok_or_else(|| internal("a coordinate axis the point space does not declare"));
        }
        Err(internal("a field of a value that is not a record"))
    }

    /// The field names of record type `record`, in declaration order.
    fn field_names(&self, record: MirType) -> Result<Vec<Symbol>, LowerError> {
        if let Some(def) = radix_mir::class_param::struct_def_of_type(record, self.kernel().context)
        {
            return self
                .kernel()
                .context
                .struct_field_order
                .get(&def)
                .cloned()
                .ok_or_else(|| internal("a record with no declared field order"));
        }
        if let Some(domain) = self.point_domain(record) {
            return Ok(domain.axes.iter().map(|axis| axis.name).collect());
        }
        Err(internal("a value that is not a record"))
    }

    /// The scalar leaves of record type `record`, in declaration order, with
    /// their paths from the record.
    fn leaves(&self, record: MirType) -> Result<Vec<Leaf>, LowerError> {
        let mut out = Vec::new();
        self.collect_leaves(record, &mut Vec::new(), &mut out)?;
        Ok(out)
    }

    fn collect_leaves(
        &self,
        record: MirType,
        prefix: &mut Vec<Symbol>,
        out: &mut Vec<Leaf>,
    ) -> Result<(), LowerError> {
        if prefix.len() >= MAX_DEPTH {
            return Err(not_yet("a record nested deeper than the lowering follows"));
        }
        for name in self.field_names(record)? {
            let ty = self.field_type(record, name)?;
            prefix.push(name);
            if self.is_record(ty) {
                self.collect_leaves(ty, prefix, out)?;
            } else if let Some(shape) = vector_shape(self.types(), ty) {
                for lane in 0..shape.width {
                    self.leaf_carrier(shape.element)?;
                    out.push((prefix.clone(), Some(lane), shape.element));
                }
            } else {
                self.leaf_carrier(ty)?;
                out.push((prefix.clone(), None, ty));
            }
            prefix.pop();
        }
        Ok(())
    }

    /// The carrier of a leaf of type `ty`, refusing a type that is no scalar
    /// slot, by name as a record field.
    fn leaf_carrier(&self, ty: MirType) -> Result<Carrier, LowerError> {
        carrier(self.types(), ty).map_err(|error| match error {
            LowerError::Unsupported { form, .. } => not_yet(format!("a record field: {form}")),
            other => other,
        })
    }

    /// Read each record parameter's leaves into the leaves of a record local:
    /// after this the body reads `p.field` as it reads the field of any record
    /// local, including a nested `p.outer.inner` chain.
    pub(super) fn record_prologue(&mut self) -> Result<(), LowerError> {
        let mut records: Vec<_> = self.bindings().params.records.iter().collect();
        records.sort_by_key(|(local, _)| local.0);
        for (local, record) in records {
            for field in &record.fields {
                match &field.kind {
                    super::RecordFieldKind::Scalar { carrier, scalar } => {
                        let (var, leaf_carrier) =
                            self.leaf_var(Slot::Local(*local), &field.path, None, field.ty)?;
                        let value = super::exact(
                            radix_kir::build::expr::field_of(&record.name, &field.field),
                            *carrier,
                            *scalar,
                        );
                        debug_assert_eq!(leaf_carrier, *carrier);
                        self.push(Stmt::Assign { var, value });
                    }
                    super::RecordFieldKind::Vector {
                        width,
                        elem_ty,
                        elem_carrier,
                        elem_scalar,
                    } => {
                        for lane in 0..*width {
                            let (var, leaf_carrier) = self.leaf_var(
                                Slot::Local(*local),
                                &field.path,
                                Some(lane),
                                *elem_ty,
                            )?;
                            let extracted = radix_kir::build::expr::extract(
                                radix_kir::build::expr::field_of(&record.name, &field.field),
                                lane,
                            );
                            let value = super::exact(extracted, *elem_carrier, *elem_scalar);
                            debug_assert_eq!(leaf_carrier, *elem_carrier);
                            self.push(Stmt::Assign { var, value });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The variable of leaf `path` (and `lane`, for a vector field) of
    /// `slot`, declared on first use.
    fn leaf_var(
        &mut self,
        slot: Slot,
        path: &[Symbol],
        lane: Option<u8>,
        ty: MirType,
    ) -> Result<(radix_kir::VarId, Carrier), LowerError> {
        let key = LeafKey {
            slot,
            path: path.to_vec(),
            lane,
        };
        if let Some(found) = self.records.leaves.get(&key) {
            return Ok(*found);
        }
        let carrier = self.leaf_carrier(ty)?;
        let var = self.declare_var(carrier);
        self.records.leaves.insert(key, (var, carrier));
        Ok((var, carrier))
    }

    /// `place` as a place inside a record slot, when it is one: a record local
    /// or temporary, with field projections only. `None` for a tensor or scalar
    /// parameter, a lane builtin and a slot that is not a record.
    pub(super) fn record_place(&self, place: &MirPlace) -> Result<Option<RecordPlace>, LowerError> {
        if self.bindings().buffer_for_place(place).is_some() {
            return Ok(None);
        }
        if let MirPlaceBase::Local(local) = place.base
            && (self.scalars.lane_vars.contains_key(&local)
                || self.bindings().params.scalars.contains_key(&local))
        {
            return Ok(None);
        }
        let (slot, mut ty) = self.slot_of(place)?;
        if !self.is_record(ty) {
            return Ok(None);
        }
        let mut path = Vec::with_capacity(place.projections.len());
        for projection in &place.projections {
            let MirProjection::Field(name) = projection else {
                // A lane of a vector field is a vector place, not a leaf.
                if vector_shape(self.types(), ty).is_some() {
                    return Ok(None);
                }
                return Err(internal("a record projection that is not a field"));
            };
            ty = self.field_type(ty, *name)?;
            path.push(*name);
        }
        Ok(Some(RecordPlace { slot, path, ty }))
    }

    /// The vector field `place` names inside a record slot, with the
    /// projections after it (a lane, or none for the whole vector): `None`
    /// when the place does not reach a vector field of a record.
    pub(super) fn record_vector_field<'p>(
        &self,
        place: &'p MirPlace,
    ) -> Result<Option<(RecordPlace, &'p [MirProjection])>, LowerError> {
        if self.bindings().buffer_for_place(place).is_some() {
            return Ok(None);
        }
        if let MirPlaceBase::Local(local) = place.base
            && (self.scalars.lane_vars.contains_key(&local)
                || self.bindings().params.scalars.contains_key(&local))
        {
            return Ok(None);
        }
        let (slot, mut ty) = self.slot_of(place)?;
        if !self.is_record(ty) {
            return Ok(None);
        }
        let mut path = Vec::new();
        for (at, projection) in place.projections.iter().enumerate() {
            let MirProjection::Field(name) = projection else {
                return Ok(None);
            };
            ty = self.field_type(ty, *name)?;
            path.push(*name);
            if vector_shape(self.types(), ty).is_some() {
                let rest = &place.projections[at + 1..];
                return Ok(Some((RecordPlace { slot, path, ty }, rest)));
            }
        }
        Ok(None)
    }

    /// The variables of the lanes of the vector field `found` names, declared
    /// on first use.
    pub(super) fn vector_field_vars(
        &mut self,
        found: &RecordPlace,
        shape: VectorShape,
    ) -> Result<Vec<(radix_kir::VarId, Carrier)>, LowerError> {
        (0..shape.width)
            .map(|lane| self.leaf_var(found.slot, &found.path, Some(lane), shape.element))
            .collect()
    }

    /// Whether the record slot `found` names is a local (whose stores apply
    /// the field's type policy) rather than a temporary.
    pub(super) fn record_narrows(found: &RecordPlace) -> bool {
        matches!(found.slot, Slot::Local(_))
    }

    /// The type of the scalar a field place names, for a place inside a record.
    pub(super) fn record_field_type(
        &self,
        place: &MirPlace,
    ) -> Result<Option<MirType>, LowerError> {
        Ok(self.record_place(place)?.map(|found| found.ty))
    }

    /// Read a field of a record local or temporary: `Some` when `place` is one.
    pub(super) fn read_record_field(
        &mut self,
        place: &MirPlace,
    ) -> Result<Option<Val>, LowerError> {
        let Some(found) = self.record_place(place)? else {
            return Ok(None);
        };
        if self.is_record(found.ty) {
            return Err(not_yet("a record used as a value"));
        }
        if vector_shape(self.types(), found.ty).is_some() {
            return Err(not_yet("a vector field used as one value"));
        }
        let (var, carrier) = self.leaf_var(found.slot, &found.path, None, found.ty)?;
        Ok(Some(Val {
            expr: radix_kir::Expr::Var(var),
            carrier,
        }))
    }

    /// Store `value` into the field `found` names.
    pub(super) fn store_record_place(
        &mut self,
        found: RecordPlace,
        value: Val,
    ) -> Result<(), LowerError> {
        if self.is_record(found.ty) {
            return Err(internal("a scalar stored into a whole record"));
        }
        if vector_shape(self.types(), found.ty).is_some() {
            return Err(internal("a scalar stored into a vector field"));
        }
        self.store_leaf(found.slot, &found.path, None, found.ty, value)
    }

    /// A store into one leaf, with the rules of a slot of the field's type.
    fn store_leaf(
        &mut self,
        slot: Slot,
        path: &[Symbol],
        lane: Option<u8>,
        ty: MirType,
        value: Val,
    ) -> Result<(), LowerError> {
        let (var, leaf_carrier) = self.leaf_var(slot, path, lane, ty)?;
        // A field of a record local is a store: its type's policy applies. A
        // field of a record temporary is an intermediate and stays exact.
        let stored = self.slot_value(
            value,
            leaf_carrier,
            ty,
            matches!(slot, Slot::Local(_)),
            super::RangeCheck::Required,
        )?;
        self.push(Stmt::Assign { var, value: stored });
        Ok(())
    }

    /// `place ← value` where `value` is a record: a copy of every leaf from
    /// the record the value reads.
    pub(super) fn assign_record(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
    ) -> Result<(), LowerError> {
        let destination = self
            .record_place(place)?
            .ok_or_else(|| not_yet("a record stored somewhere other than a local"))?;
        let MirValueKind::Operand(source) = &value.kind else {
            return Err(internal("a record value that is not a copy of a record"));
        };
        self.copy_record(destination, source)
    }

    /// Copy every leaf of the record `source` names into `destination`.
    fn copy_record(
        &mut self,
        destination: RecordPlace,
        source: &MirOperand,
    ) -> Result<(), LowerError> {
        for (path, lane, ty, value) in self.read_record(&destination, source)? {
            self.store_leaf(destination.slot, &path, lane, ty, value)?;
        }
        Ok(())
    }

    /// The value of every leaf of the record `source` names, with the path it
    /// takes inside `destination`: the reads of a copy, before any write.
    #[allow(clippy::type_complexity)]
    fn read_record(
        &mut self,
        destination: &RecordPlace,
        source: &MirOperand,
    ) -> Result<Vec<(Vec<Symbol>, Option<u8>, MirType, Val)>, LowerError> {
        let source_place = match source {
            MirOperand::Temp(temp) => MirPlace::temp(*temp),
            MirOperand::Place(place) => place.clone(),
            _ => return Err(internal("a record that is not read from a place")),
        };
        // A copy stands in for sharing, which is the same value unless the
        // source can still change.
        if let MirPlaceBase::Local(local) = source_place.base
            && self
                .function()
                .locals
                .iter()
                .any(|candidate| candidate.id == local && candidate.mutable)
        {
            return Err(not_yet("a copy of a record held in a mutable local"));
        }
        let source = self
            .record_place(&source_place)?
            .ok_or_else(|| internal("a record read from a place that is not a record"))?;
        if !self.is_record(source.ty) || !self.is_record(destination.ty) {
            return Err(internal("a record copy between a record and a scalar"));
        }
        let mut reads = Vec::new();
        for (suffix, lane, ty) in self.leaves(destination.ty)? {
            let from_path: Vec<Symbol> = source.path.iter().chain(&suffix).copied().collect();
            let to_path: Vec<Symbol> = destination.path.iter().chain(&suffix).copied().collect();
            let (from, from_carrier) = self.leaf_var(source.slot, &from_path, lane, ty)?;
            let value = Val {
                expr: radix_kir::Expr::Var(from),
                carrier: from_carrier,
            };
            reads.push((to_path, lane, ty, value));
        }
        Ok(reads)
    }

    /// `value` as it is now, when it names a leaf variable: a later store to
    /// the leaf must not change it.
    fn snapshot_leaf(&mut self, value: Val) -> Val {
        let radix_kir::Expr::Var(var) = value.expr else {
            return value;
        };
        if !self.records.leaves.values().any(|(leaf, _)| *leaf == var) {
            return value;
        }
        let copy = self.fresh();
        self.push(Stmt::Let {
            var: copy,
            value: value.expr,
        });
        Val {
            expr: radix_kir::Expr::Var(copy),
            carrier: value.carrier,
        }
    }

    /// A construction statement. Nominal records with named fields and concrete
    /// non-mapping space points with ordered axis coordinates are scalarized:
    /// each field is assigned to its leaf, a nested record field is copied.
    pub(super) fn construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Result<(), LowerError> {
        let declared = self.field_names(aggregate.ty)?;
        let owned_fields: Vec<radix_mir::MirNamedOperand>;
        let fields: &[radix_mir::MirNamedOperand] = match (&aggregate.kind, &aggregate.fields) {
            (MirAggregateKind::Struct(_), MirAggregateFields::Named(fields)) => fields,
            (MirAggregateKind::Point, MirAggregateFields::Ordered(items))
                if self.point_domain(aggregate.ty).is_some() =>
            {
                if items.len() != declared.len() {
                    return Err(internal(
                        "a point construction whose coordinate count does not match its space",
                    ));
                }
                let mut mapped = Vec::with_capacity(items.len());
                for (name, item) in declared.iter().copied().zip(items) {
                    let radix_mir::MirAggregateItem::Operand(value) = item else {
                        return Err(not_yet("a spread coordinate in a point construction"));
                    };
                    mapped.push(radix_mir::MirNamedOperand {
                        name,
                        value: value.clone(),
                    });
                }
                owned_fields = mapped;
                &owned_fields
            }
            _ => return Err(not_yet("an aggregate construction")),
        };
        let destination = self
            .record_place(destination)?
            .ok_or_else(|| not_yet("a record constructed somewhere other than a local"))?;
        if !self.is_record(destination.ty) {
            return Err(internal("a record constructed into a scalar"));
        }
        if declared
            .iter()
            .any(|name| !fields.iter().any(|field| field.name == *name))
        {
            return Err(internal("a record construction that omits a field"));
        }
        // Every operand is read before any field is written: a field may read
        // the record being built (`p ← Point { x: p.y, y: p.x }`).
        let mut writes = Vec::new();
        for field in fields {
            let ty = self.field_type(aggregate.ty, field.name)?;
            let mut path = destination.path.clone();
            path.push(field.name);
            if self.is_record(ty) {
                let nested = RecordPlace {
                    slot: destination.slot,
                    path,
                    ty,
                };
                for (path, lane, ty, value) in self.read_record(&nested, &field.value)? {
                    let value = self.snapshot_leaf(value);
                    writes.push((path, lane, ty, value));
                }
            } else if let Some(shape) = vector_shape(self.types(), ty) {
                for (lane, value) in self
                    .vector_operand(&field.value, shape)?
                    .into_iter()
                    .enumerate()
                {
                    let lane =
                        // target: a vector lane index is a u8
                        u8::try_from(lane).map_err(|_| impossible("a vector past 255 lanes"))?;
                    writes.push((path.clone(), Some(lane), shape.element, value));
                }
            } else {
                let value = self.operand(&field.value, carrier(self.types(), ty).ok())?;
                let value = self.bind(value);
                let value = self.snapshot_leaf(value);
                writes.push((path, None, ty, value));
            }
        }
        for (path, lane, ty, value) in writes {
            self.store_leaf(destination.slot, &path, lane, ty, value)?;
        }
        Ok(())
    }
}
