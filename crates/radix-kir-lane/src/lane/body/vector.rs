//! Vectors in a user lane kernel's body: register vectors held lane by lane,
//! and vector cells of a tensor read and written as consecutive scalar cells.
//!
//! A vector slot (a local or a temporary of a vector type) is one KIR variable
//! per lane. A tensor whose element is a vector is one scalar buffer of the
//! lane type, `width` cells per element: element `row`, lane `k` is cell
//! `row * width + k`, the dispatcher's own packed layout. Nothing here uses a
//! KIR vector type, so every printer prints it.
//!
//! # Places
//!
//! The places the body names are:
//!
//! * a vector slot, whole (a copy or an aggregate construction) or one lane of
//!   it by a literal lane or a run-time index;
//! * a vector cell `buffer[row]`, whole (a row read into a slot or a slot
//!   stored as a row), or one lane of it `buffer[row][lane]`.
//!
//! # Faults
//!
//! A run-time lane index the checker did not prove in range is
//! [`FAULT_FATAL_BOUNDS`] with the index as detail, exactly as a tensor index
//! is, on every target: the lane is checked against the vector's width before
//! the access, so a lane past the width never reads the next row. A row index
//! is checked as for any tensor (the printer, or the element count on a GPU
//! target); a row outside the tensor lands outside the lane buffer, whose
//! length is `width` times its row count.

use super::{Body, Buffer, Carrier, Slot, Val, convert, exact, int_const, landing, uint_const};
use crate::LowerError;
use crate::lane::types::{VectorShape, carrier, internal, not_yet, vector_shape};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, CompareOp, StorePolicy};
use radix_kir::param::AlignFact;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, FAULT_FATAL_BOUNDS, Place, ScalarType, Stmt, VarId};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirOperand, MirPlace,
    MirPlaceBase, MirProjection, MirValue, MirValueKind,
};

/// The storage of one vector the body names.
#[derive(Debug, Clone)]
pub(super) enum VectorPlace {
    /// A vector slot: one variable per lane.
    Slot {
        vars: Vec<(VarId, Carrier)>,
        shape: VectorShape,
        /// Whether the slot is a local, whose stores apply its type's policy
        /// (a temporary keeps the exact value).
        narrows: bool,
    },
    /// Element `row` of a vector tensor, its first lane at cell `row * width`.
    /// `in_domain` says the row is known to lie within the buffer's cell count
    /// (the checker proved it, or the body bounds-checks it against the known
    /// count), so `row * width + lane` fits the signed index word.
    Cell {
        buffer: Buffer,
        row: Val,
        width: u8,
        in_domain: bool,
    },
}

/// Which lane of a vector a place names.
#[derive(Debug, Clone)]
enum LaneSel {
    /// A literal lane, in range by construction.
    Const(u8),
    /// A run-time lane: an exact integer, and whether the checker proved it in
    /// range. An unsigned lane keeps its own value in `unsigned`, which is the
    /// one the bounds check reads: `value` is its conversion to a signed
    /// integer, which only a lane in range survives.
    Dynamic {
        value: Val,
        proven: bool,
        unsigned: Option<Val>,
    },
}

impl Body<'_> {
    /// Read each vector parameter's lanes into the variables of a vector slot:
    /// after this the body reads the parameter as it reads any vector local.
    pub(super) fn vector_prologue(&mut self) -> Result<(), LowerError> {
        let mut vectors: Vec<_> = self.bindings().params.vectors.iter().collect();
        vectors.sort_by_key(|(local, _)| local.0);
        for (local, lanes) in vectors {
            let param = self
                .function()
                .params
                .iter()
                .find(|param| param.local == *local)
                .ok_or_else(|| internal("a vector parameter the helper does not declare"))?;
            let shape = vector_shape(self.types(), param.ty)
                .ok_or_else(|| internal("a vector argument for a parameter that is no vector"))?;
            if lanes.len() != usize::from(shape.width) {
                return Err(internal(
                    "a vector argument of another width than its parameter",
                ));
            }
            let vars = self.vector_slot(Slot::Local(*local), shape)?;
            for ((var, carrier), (expr, scalar)) in vars.into_iter().zip(lanes) {
                let value = if *scalar == carrier.scalar() {
                    expr.clone()
                } else {
                    convert(expr.clone(), carrier.scalar())
                };
                self.push(Stmt::Assign { var, value });
            }
        }
        Ok(())
    }

    // ---- places -----------------------------------------------------------------

    /// The vector `place` names, with the projections left after it: `None`
    /// when the place is not in a vector.
    fn vector_place<'p>(
        &mut self,
        place: &'p MirPlace,
    ) -> Result<Option<(VectorPlace, &'p [MirProjection])>, LowerError> {
        if let Some((buffer, projections)) = self.bindings().buffer_for_place(place) {
            let Some(width) = buffer.lanes else {
                return Ok(None);
            };
            let buffer = buffer.clone();
            let Some((first, rest)) = projections.split_first() else {
                return Err(not_yet("a vector tensor used as a value"));
            };
            // A row the body bounds-checks against the buffer's count, or that
            // the checker proved in range, stays inside the index domain; an
            // unchecked row (the unsafe tier) does not, and keeps the exact
            // multiplication that a target without a wide carrier refuses.
            let in_domain = first.is_proven_index() || self.bindings().policy.bounds.emits_checks();
            let row = self.index_of(&buffer, first)?;
            let row = self.bind(Val {
                expr: convert(row.expr, ScalarType::I64),
                carrier: Carrier::Int,
            });
            return Ok(Some((
                VectorPlace::Cell {
                    buffer,
                    row,
                    width,
                    in_domain,
                },
                rest,
            )));
        }
        if let Some((found, rest)) = self.record_vector_field(place)? {
            let Some(shape) = vector_shape(self.types(), found.ty) else {
                return Ok(None);
            };
            let vars = self.vector_field_vars(&found, shape)?;
            return Ok(Some((
                VectorPlace::Slot {
                    vars,
                    shape,
                    narrows: Self::record_narrows(&found),
                },
                rest,
            )));
        }
        let ((slot, ty), is_param) = match place.base {
            MirPlaceBase::Local(local) => (
                self.slot_of(place)?,
                self.bindings().params.scalars.contains_key(&local)
                    || self.bindings().params.lanes.contains_key(&local),
            ),
            MirPlaceBase::Temp(_) => (self.slot_of(place)?, false),
        };
        if is_param {
            return Ok(None);
        }
        let Some(shape) = vector_shape(self.types(), ty) else {
            return Ok(None);
        };
        let vars = self.vector_slot(slot, shape)?;
        let narrows = matches!(slot, Slot::Local(_));
        Ok(Some((
            VectorPlace::Slot {
                vars,
                shape,
                narrows,
            },
            &place.projections,
        )))
    }

    /// The variables of a vector slot, declared on first use.
    fn vector_slot(
        &mut self,
        slot: Slot,
        shape: VectorShape,
    ) -> Result<Vec<(VarId, Carrier)>, LowerError> {
        if let Some(found) = self.vectors.slots.get(&slot) {
            return Ok(found.clone());
        }
        let lane = carrier(self.types(), shape.element)?;
        let mut vars = Vec::with_capacity(usize::from(shape.width));
        for _ in 0..shape.width {
            let var = self.declare_var(lane);
            vars.push((var, lane));
        }
        self.vectors.slots.insert(slot, vars.clone());
        Ok(vars)
    }

    /// The lane a single projection selects.
    fn lane_of(&mut self, projection: &MirProjection) -> Result<LaneSel, LowerError> {
        match projection {
            MirProjection::VectorLane(lane) => Ok(LaneSel::Const(*lane)),
            MirProjection::Index(index) | MirProjection::ProvenIndex(index) => {
                let value = self.operand(index, Some(Carrier::Int))?;
                if !value.carrier.is_int() {
                    return Err(internal("a vector lane index that is not an integer"));
                }
                let proven = projection.is_proven_index();
                if value.carrier == Carrier::UInt {
                    // A lane past the signed range is a bounds fault, so it
                    // must not be converted before the check (the conversion
                    // is evaluated where the lane is used, after it).
                    let unsigned = self.bind(value);
                    let value = Val {
                        expr: convert(unsigned.expr.clone(), ScalarType::I64),
                        carrier: Carrier::Int,
                    };
                    return Ok(LaneSel::Dynamic {
                        value,
                        proven,
                        unsigned: Some(unsigned),
                    });
                }
                let value = self.coerce_index(value)?;
                Ok(LaneSel::Dynamic {
                    value,
                    proven,
                    unsigned: None,
                })
            }
            _ => Err(internal("a vector projection that is not a lane")),
        }
    }

    /// An integer index as an exact signed value, bound once.
    fn coerce_index(&mut self, value: Val) -> Result<Val, LowerError> {
        let expr = self.coerce_with(value, Carrier::Int, StorePolicy::Plain)?;
        Ok(self.bind(Val {
            expr,
            carrier: Carrier::Int,
        }))
    }

    /// The fatal bounds fault of a run-time lane outside `0..width`.
    fn check_lane(&mut self, lane: &LaneSel, width: u8) {
        let LaneSel::Dynamic {
            value,
            proven: false,
            unsigned,
        } = lane
        else {
            return;
        };
        if self.bindings().policy.bounds.is_unchecked() {
            return;
        }
        if let Some(unsigned) = unsigned {
            let detail = self
                .bindings()
                .policy
                .bounds
                .has_body_counts()
                .then(|| unsigned.expr.clone());
            self.fault_with(
                Expr::compare(
                    CompareOp::Ge,
                    unsigned.expr.clone(),
                    uint_const(u64::from(width)),
                ),
                FAULT_FATAL_BOUNDS,
                detail,
            );
            return;
        }
        // A GPU fault names the index; the CPU status record has no word for it.
        let detail = self
            .bindings()
            .policy
            .bounds
            .has_body_counts()
            .then(|| value.expr.clone());
        self.fault_with(
            Expr::compare(CompareOp::Lt, value.expr.clone(), int_const(0)),
            FAULT_FATAL_BOUNDS,
            detail.clone(),
        );
        self.fault_with(
            Expr::compare(
                CompareOp::Ge,
                value.expr.clone(),
                int_const(i64::from(width)),
            ),
            FAULT_FATAL_BOUNDS,
            detail,
        );
    }

    /// The cell index of lane `lane` of the element at `row`: `row * width + lane`.
    ///
    /// `in_domain` makes the scaling wrapping: a row inside the buffer's cell
    /// count keeps `row * width + lane` inside the index domain
    /// ([`radix_kir::program::INDEX_LIMIT`], which
    /// [`Program::check_index_domain`](radix_kir::Program::check_index_domain)
    /// holds every launched tensor to), and `width` is a literal lane count, so
    /// the product and the sum are exact in the signed word. A target that
    /// refuses plain signed arithmetic for a wider carrier then takes the span
    /// its index really needs, as the slab remap does.
    fn cell_index(row: &Val, width: u8, lane: Expr, in_domain: bool) -> Expr {
        let scale = |value: Expr, by: Expr| {
            if in_domain {
                Expr::arith(ArithOp::WrapMul, value, by)
            } else {
                expr::mul(value, by)
            }
        };
        let shift = |value: Expr, by: Expr| {
            if in_domain {
                Expr::arith(ArithOp::WrapAdd, value, by)
            } else {
                expr::add(value, by)
            }
        };
        shift(scale(row.expr.clone(), int_const(i64::from(width))), lane)
    }

    fn lane_expr(lane: &LaneSel) -> Expr {
        match lane {
            LaneSel::Const(lane) => int_const(i64::from(*lane)),
            LaneSel::Dynamic { value, .. } => value.expr.clone(),
        }
    }

    fn load_cell(&mut self, buffer: &Buffer, index: Expr) -> Result<Val, LowerError> {
        let index = self.slab_index(
            &buffer.name,
            Val {
                expr: index,
                carrier: Carrier::Int,
            },
        );
        let read = Val {
            expr: exact(
                Expr::Load {
                    from: Place::Buffer {
                        param: buffer.name.clone(),
                        index: Box::new(index),
                    },
                    width: AccessWidth::W1,
                    align: AlignFact::Element,
                },
                buffer.cell.carrier,
                buffer.cell.scalar,
            ),
            carrier: buffer.cell.carrier,
        };
        // A trapping float cell holds only finite values: its store checked
        // (the cooperative split, or the plain store's policy). Bind the read
        // and let its variable carry the fact to an extremum, as the scalar
        // read does.
        if buffer.cell.policy == StorePolicy::Trapping && buffer.cell.carrier.is_float() {
            let bound = self.bind(read);
            if let Expr::Var(var) = bound.expr {
                self.facts.finite_vars.insert(var);
            }
            return Ok(bound);
        }
        Ok(read)
    }

    // ---- one lane ---------------------------------------------------------------

    /// Whether `place` names a lane of a vector (a slot or a cell).
    pub(super) fn is_lane_place(&self, place: &MirPlace) -> bool {
        if let Some((buffer, projections)) = self.bindings().buffer_for_place(place) {
            return buffer.lanes.is_some() && projections.len() == 2;
        }
        match place.base {
            MirPlaceBase::Local(local) => {
                if self.bindings().params.scalars.contains_key(&local)
                    || self.bindings().params.lanes.contains_key(&local)
                {
                    false
                } else {
                    self.is_lane_of_slot_vector(place)
                }
            }
            MirPlaceBase::Temp(_) => self.is_lane_of_slot_vector(place),
        }
    }

    /// Whether `place` names one lane of a vector slot, or of a vector field
    /// of a record slot.
    fn is_lane_of_slot_vector(&self, place: &MirPlace) -> bool {
        if let Ok(Some((_, rest))) = self.record_vector_field(place) {
            return rest.len() == 1;
        }
        self.slot_vector(place) && place.projections.len() == 1
    }

    /// Whether the slot `place` is based on holds a vector.
    fn slot_vector(&self, place: &MirPlace) -> bool {
        self.slot_of(place)
            .is_ok_and(|(_, ty)| vector_shape(self.types(), ty).is_some())
    }

    /// Read one lane of a vector place.
    pub(super) fn read_lane(&mut self, place: &MirPlace) -> Result<Val, LowerError> {
        let (vector, rest) = self
            .vector_place(place)?
            .ok_or_else(|| internal("a read through a place projection"))?;
        let [projection] = rest else {
            return Err(not_yet("a vector read through other than one lane"));
        };
        let lane = self.lane_of(projection)?;
        match vector {
            VectorPlace::Slot { vars, shape, .. } => {
                self.check_lane(&lane, shape.width);
                match lane {
                    LaneSel::Const(lane) => {
                        let (var, carrier) = *vars
                            .get(usize::from(lane))
                            .ok_or_else(|| internal("a vector lane past its width"))?;
                        Ok(Val {
                            expr: Expr::Var(var),
                            carrier,
                        })
                    }
                    LaneSel::Dynamic { value, .. } => {
                        // The last lane is the default: the lane was checked.
                        let mut chosen = None;
                        for (position, (var, _)) in vars.iter().enumerate().rev() {
                            chosen = Some(match chosen {
                                None => Expr::Var(*var),
                                Some(rest) => expr::select(
                                    expr::eq(
                                        value.expr.clone(),
                                        int_const(i64::try_from(position).unwrap_or(0)),
                                    ),
                                    Expr::Var(*var),
                                    rest,
                                ),
                            });
                        }
                        let carrier = vars
                            .first()
                            .map(|(_, carrier)| *carrier)
                            .ok_or_else(|| internal("a vector of no lanes"))?;
                        Ok(self.bind(Val {
                            expr: chosen.ok_or_else(|| internal("a vector of no lanes"))?,
                            carrier,
                        }))
                    }
                }
            }
            VectorPlace::Cell {
                buffer,
                row,
                width,
                in_domain,
            } => {
                self.check_lane(&lane, width);
                let index = Self::cell_index(&row, width, Self::lane_expr(&lane), in_domain);
                self.load_cell(&buffer, index)
            }
        }
    }

    /// Store `value` into one lane of a vector place.
    pub(super) fn store_lane(&mut self, place: &MirPlace, value: Val) -> Result<(), LowerError> {
        let (vector, rest) = self
            .vector_place(place)?
            .ok_or_else(|| internal("a store through a place projection"))?;
        let [projection] = rest else {
            return Err(not_yet("a vector store through other than one lane"));
        };
        let lane = self.lane_of(projection)?;
        match vector {
            VectorPlace::Slot {
                vars,
                shape,
                narrows,
            } => {
                self.check_lane(&lane, shape.width);
                // The value meets the lane type's range once, whichever lane it
                // lands in.
                let value = if narrows {
                    self.fit_or_fault(value, shape.element, super::RangeCheck::Required)
                } else {
                    value
                };
                let value = self.bind(value);
                match lane {
                    LaneSel::Const(lane) => {
                        let (var, carrier) = *vars
                            .get(usize::from(lane))
                            .ok_or_else(|| internal("a vector lane past its width"))?;
                        let stored = self.slot_lane_value(value, carrier, shape, narrows)?;
                        self.push(Stmt::Assign { var, value: stored });
                    }
                    LaneSel::Dynamic { value: index, .. } => {
                        for (position, (var, carrier)) in vars.iter().enumerate() {
                            let stored =
                                self.slot_lane_value(value.clone(), *carrier, shape, narrows)?;
                            self.push(Stmt::If {
                                cond: expr::eq(
                                    index.expr.clone(),
                                    int_const(i64::try_from(position).unwrap_or(0)),
                                ),
                                then_block: vec![Stmt::Assign {
                                    var: *var,
                                    value: stored,
                                }],
                                else_block: Vec::new(),
                            });
                        }
                    }
                }
                Ok(())
            }
            VectorPlace::Cell {
                buffer,
                row,
                width,
                in_domain,
            } => {
                self.check_lane(&lane, width);
                let index = Self::cell_index(&row, width, Self::lane_expr(&lane), in_domain);
                self.store_cell(&buffer, index, value)
            }
        }
    }

    /// `value` as the lane of a vector slot holds it: the carrier's own, then
    /// the lane type's clamp or reduction when the slot is a local.
    fn slot_lane_value(
        &mut self,
        value: Val,
        carrier: Carrier,
        shape: VectorShape,
        narrows: bool,
    ) -> Result<Expr, LowerError> {
        self.slot_value_unchecked(value, carrier, shape.element, narrows)
    }

    fn store_cell(&mut self, buffer: &Buffer, index: Expr, value: Val) -> Result<(), LowerError> {
        let index = self.slab_index(
            &buffer.name,
            Val {
                expr: index,
                carrier: Carrier::Int,
            },
        );
        let stored = self.coerce_with(value, buffer.cell.carrier, landing(buffer.cell.policy))?;
        self.push_buffer_store(buffer, index, stored)
    }

    // ---- whole vectors ----------------------------------------------------------

    /// The lanes of the vector `operand` names.
    pub(super) fn vector_operand(
        &mut self,
        operand: &MirOperand,
        shape: VectorShape,
    ) -> Result<Vec<Val>, LowerError> {
        self.vector_operand_width(operand, shape.width)
    }

    /// Read a vector when the operation fixes its width independently of its lane type.
    pub(super) fn vector_operand_width(
        &mut self,
        operand: &MirOperand,
        width: u8,
    ) -> Result<Vec<Val>, LowerError> {
        let lanes = match operand {
            MirOperand::Value(id) => self
                .vectors
                .values
                .get(id)
                .cloned()
                .ok_or_else(|| internal("a vector value read before it is defined"))?,
            MirOperand::Temp(temp) => self.read_vector(&MirPlace::temp(*temp), width)?,
            MirOperand::Place(place) => self.read_vector(place, width)?,
            MirOperand::Constant(_) => return Err(not_yet("a vector constant")),
        };
        if lanes.len() != usize::from(width) {
            return Err(internal("a vector of another width than its use"));
        }
        Ok(lanes)
    }

    /// Every lane of the vector `place` names.
    fn read_vector(&mut self, place: &MirPlace, width: u8) -> Result<Vec<Val>, LowerError> {
        if let Some(lanes) = self.read_record_cell_vector(place)? {
            if lanes.len() != usize::from(width) {
                return Err(internal("a vector of another width than its use"));
            }
            return Ok(lanes);
        }
        let Some((vector, rest)) = self.vector_place(place)? else {
            return Err(not_yet("a by-value vector parameter"));
        };
        if !rest.is_empty() {
            return Err(not_yet("a vector read through a projection"));
        }
        let lanes = match vector {
            VectorPlace::Slot { vars, .. } => vars
                .into_iter()
                .map(|(var, carrier)| Val {
                    expr: Expr::Var(var),
                    carrier,
                })
                .collect(),
            VectorPlace::Cell {
                buffer,
                row,
                width,
                in_domain,
            } => {
                let mut lanes = Vec::with_capacity(usize::from(width));
                for lane in 0..width {
                    lanes.push(self.load_cell(
                        &buffer,
                        Self::cell_index(&row, width, int_const(i64::from(lane)), in_domain),
                    )?);
                }
                lanes
            }
        };
        if lanes.len() != usize::from(width) {
            return Err(internal("a vector of another width than its use"));
        }
        // A cell's lanes are read now; a slot's variables may be written by
        // the store that follows, so the lanes are bound as values.
        Ok(lanes.into_iter().map(|lane| self.snapshot(lane)).collect())
    }

    /// `value` bound to a fresh value, unless it is a constant.
    pub(super) fn snapshot(&mut self, value: Val) -> Val {
        if matches!(value.expr, Expr::Const(_)) {
            return value;
        }
        let var = self.fresh();
        self.push(Stmt::Let {
            var,
            value: value.expr,
        });
        Val {
            expr: Expr::Var(var),
            carrier: value.carrier,
        }
    }

    /// Store every lane of a vector into `place`.
    pub(super) fn store_vector(
        &mut self,
        place: &MirPlace,
        lanes: Vec<Val>,
        shape: VectorShape,
    ) -> Result<(), LowerError> {
        let Some((vector, rest)) = self.vector_place(place)? else {
            return Err(not_yet("a store of a vector through a place projection"));
        };
        if !rest.is_empty() || lanes.len() != usize::from(shape.width) {
            return Err(not_yet("a vector store through a projection"));
        }
        match vector {
            VectorPlace::Slot {
                vars,
                shape,
                narrows,
            } => {
                for ((var, carrier), lane) in vars.into_iter().zip(lanes) {
                    let lane = if narrows {
                        self.fit_or_fault(lane, shape.element, super::RangeCheck::Required)
                    } else {
                        lane
                    };
                    let stored = self.slot_lane_value(lane, carrier, shape, narrows)?;
                    self.push(Stmt::Assign { var, value: stored });
                }
                Ok(())
            }
            VectorPlace::Cell {
                buffer,
                row,
                width,
                in_domain,
            } => {
                for (position, lane) in lanes.into_iter().enumerate() {
                    let index = Self::cell_index(
                        &row,
                        width,
                        int_const(i64::try_from(position).unwrap_or(0)),
                        in_domain,
                    );
                    self.store_cell(&buffer, index, lane)?;
                }
                Ok(())
            }
        }
    }

    /// `place <- value` where the value is a vector.
    pub(super) fn assign_vector(
        &mut self,
        place: &MirPlace,
        value: &MirValue,
        shape: VectorShape,
    ) -> Result<(), LowerError> {
        let MirValueKind::Operand(operand) = &value.kind else {
            return Err(not_yet("a vector computed by an operator"));
        };
        let lanes = self.vector_operand(operand, shape)?;
        self.vectors.values.insert(value.id, lanes.clone());
        self.store_vector(place, lanes, shape)
    }

    /// Build a vector from its lanes into `destination`.
    pub(super) fn construct_vector(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> Result<(), LowerError> {
        let Some(shape) = vector_shape(self.types(), aggregate.ty) else {
            return Err(internal("an aggregate construction"));
        };
        let (MirAggregateKind::Vector, MirAggregateFields::Ordered(items)) =
            (&aggregate.kind, &aggregate.fields)
        else {
            return Err(internal("an aggregate construction"));
        };
        if items.len() != usize::from(shape.width) {
            return Err(internal("a vector construction of another arity"));
        }
        let lane_carrier = carrier(self.types(), shape.element)?;
        let mut lanes = Vec::with_capacity(items.len());
        for item in items {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(not_yet("a vector construction with a spread"));
            };
            let lane = self.operand(operand, Some(lane_carrier))?;
            // Every lane is read before any lane is written: the destination
            // may be a source (a swizzle).
            let lane = self.snapshot(lane);
            lanes.push(lane);
        }
        self.store_vector(destination, lanes, shape)
    }

    // ---- kernel rank-1 slice ↔ register vector bridge --------------------------

    fn slice_vector_buffer_and_extent(
        &self,
        base: &MirOperand,
        extent: &MirOperand,
    ) -> Result<(Buffer, u8), LowerError> {
        let place = match base {
            MirOperand::Place(place) => place,
            MirOperand::Temp(temp) => {
                return Err(not_yet(format!("a vector slice of temporary {temp:?}")));
            }
            _ => return Err(not_yet("a vector slice of a non-buffer value")),
        };
        let Some((buffer, rest)) = self.bindings().buffer_for_place(place) else {
            return Err(not_yet(
                "a vector slice of a tensor that is not a kernel buffer",
            ));
        };
        if !rest.is_empty() {
            return Err(not_yet("a vector slice of a projected kernel buffer"));
        }
        if buffer.record.is_some() || buffer.packed.is_some() || buffer.lanes.is_some() {
            return Err(not_yet(
                "a vector slice of a packed, record or vector tensor",
            ));
        }
        let width = match extent {
            MirOperand::Constant(radix_mir::MirConstant::Int(v @ 2..=4)) => {
                u8::try_from(*v).unwrap_or(0)
            }
            MirOperand::Constant(radix_mir::MirConstant::UInt(v @ 2..=4)) => {
                u8::try_from(*v).unwrap_or(0)
            }
            _ => {
                return Err(internal(
                    "a tensor slice vector extent outside constant {2, 3, 4}",
                ));
            }
        };
        Ok((buffer.clone(), width))
    }

    /// Check that `[offset, offset + extent)` lies inside `[0, count)` without
    /// risking signed or unsigned overflow.
    fn check_slice_bounds(&mut self, offset: Val, count: Expr, extent: u8) -> Val {
        let offset = self.bind(offset);
        if offset.carrier != Carrier::UInt {
            self.fault_with(
                Expr::compare(CompareOp::Lt, offset.expr.clone(), int_const(0)),
                FAULT_FATAL_BOUNDS,
                Some(offset.expr.clone()),
            );
        }
        let (limit, extent_expr) = if offset.carrier == Carrier::UInt {
            (
                convert(count, ScalarType::U64),
                uint_const(u64::from(extent)),
            )
        } else {
            (count, int_const(i64::from(extent)))
        };
        let limit = self.bind(Val {
            expr: limit,
            carrier: if offset.carrier == Carrier::UInt {
                Carrier::UInt
            } else {
                Carrier::Int
            },
        });
        self.fault_with(
            Expr::compare(CompareOp::Lt, limit.expr.clone(), extent_expr.clone()),
            FAULT_FATAL_BOUNDS,
            Some(offset.expr.clone()),
        );
        let max_start = Expr::arith(ArithOp::WrapSub, limit.expr, extent_expr);
        self.fault_with(
            Expr::compare(CompareOp::Gt, offset.expr.clone(), max_start),
            FAULT_FATAL_BOUNDS,
            Some(offset.expr.clone()),
        );
        offset
    }

    /// Return `AlignFact::Bytes(16)` iff both the buffer base and `index * elem_bytes`
    /// are provably divisible by 16; otherwise `AlignFact::Element`.
    fn slice_vector_align(&self, buffer: &Buffer, index: &Expr) -> AlignFact {
        let base_align = self
            .bindings()
            .buffers
            .aligns
            .get(&buffer.name)
            .copied()
            .unwrap_or(AlignFact::Element);
        let AlignFact::Bytes(bytes) = base_align else {
            return AlignFact::Element;
        };
        if bytes < 16 || !bytes.is_multiple_of(16) {
            return AlignFact::Element;
        }
        let elem_bytes = u128::from(buffer.cell.scalar.size_bytes());
        if elem_bytes >= 16 && elem_bytes.is_multiple_of(16) {
            return AlignFact::Bytes(16);
        }
        if elem_bytes == 0 || !16_u128.is_multiple_of(elem_bytes) {
            return AlignFact::Element;
        }
        let factor = (16 / elem_bytes) as i128;
        if self.emit.index_residue(index, factor) == Some(0) {
            AlignFact::Bytes(16)
        } else {
            AlignFact::Element
        }
    }

    fn slice_index_plus(&self, base_index: &Expr, delta: i64, wrapping: bool) -> Expr {
        let op = if wrapping {
            ArithOp::WrapAdd
        } else {
            ArithOp::Add
        };
        Expr::arith(op, base_index.clone(), int_const(delta))
    }

    fn extract_wide_load(
        &mut self,
        buffer: &Buffer,
        index: Expr,
        width: AccessWidth,
        lanes: u8,
    ) -> Vec<Val> {
        let align = self.slice_vector_align(buffer, &index);
        let load = Expr::Load {
            from: Place::Buffer {
                param: buffer.name.clone(),
                index: Box::new(index),
            },
            width,
            align,
        };
        let loaded = self.fresh();
        self.push(Stmt::Let {
            var: loaded,
            value: load,
        });
        (0..lanes)
            .map(|lane| {
                let value = exact(
                    Expr::Extract {
                        vector: Box::new(Expr::Var(loaded)),
                        lane,
                    },
                    buffer.cell.carrier,
                    buffer.cell.scalar,
                );
                Val {
                    expr: value,
                    carrier: buffer.cell.carrier,
                }
            })
            .collect()
    }

    fn load_slice_scalar(&mut self, buffer: &Buffer, index: Expr) -> Val {
        let align = self.slice_vector_align(buffer, &index);
        let value = exact(
            Expr::Load {
                from: Place::Buffer {
                    param: buffer.name.clone(),
                    index: Box::new(index),
                },
                width: AccessWidth::W1,
                align,
            },
            buffer.cell.carrier,
            buffer.cell.scalar,
        );
        Val {
            expr: value,
            carrier: buffer.cell.carrier,
        }
    }

    /// Lower `TensorSliceVectorLoad(base, offset, extent)` directly into
    /// width- and alignment-carrying KIR loads (`W2`, `W2+W1`, or `W4`).
    pub(super) fn tensor_slice_vector_load(
        &mut self,
        destination: &MirPlace,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let [base, offset_op, extent_op] = args else {
            return Err(internal(
                "a tensor slice vector load with other than three arguments",
            ));
        };
        let (buffer, extent) = self.slice_vector_buffer_and_extent(base, extent_op)?;
        let Some((
            VectorPlace::Slot {
                vars,
                shape,
                narrows,
            },
            rest,
        )) = self.vector_place(destination)?
        else {
            return Err(internal(
                "a tensor slice vector load destination that is not a vector slot",
            ));
        };
        if !rest.is_empty() || vars.len() != usize::from(extent) {
            return Err(internal(
                "a tensor slice vector load destination shape mismatch",
            ));
        }
        let offset = self.operand(offset_op, Some(Carrier::Int))?;
        if !offset.carrier.is_int() {
            return Err(internal(
                "a tensor slice vector load offset that is not an integer",
            ));
        }
        let checked_bounds = self.bindings().policy.bounds.emits_checks();
        let offset = if checked_bounds {
            let count = self
                .bindings()
                .policy
                .bounds
                .count_of(&buffer.name)
                .cloned()
                .ok_or_else(|| {
                    not_yet("an unproven slice offset into a buffer of unknown length")
                })?;
            self.check_slice_bounds(offset, count, extent)
        } else {
            self.bind(offset)
        };
        let base_index = self.slab_index(&buffer.name, offset);
        let lanes = match extent {
            2 => self.extract_wide_load(&buffer, base_index, AccessWidth::W2, 2),
            3 => {
                let tail_index = self.slice_index_plus(&base_index, 2, checked_bounds);
                let mut lanes = self.extract_wide_load(&buffer, base_index, AccessWidth::W2, 2);
                lanes.push(self.load_slice_scalar(&buffer, tail_index));
                lanes
            }
            4 => self.extract_wide_load(&buffer, base_index, AccessWidth::W4, 4),
            _ => return Err(internal("extent checked to be in {2, 3, 4}")),
        };
        for ((var, carrier), lane) in vars.into_iter().zip(lanes) {
            let lane = if narrows {
                self.fit_or_fault(lane, shape.element, super::RangeCheck::Required)
            } else {
                lane
            };
            let stored = self.slot_lane_value(lane, carrier, shape, narrows)?;
            self.push(Stmt::Assign { var, value: stored });
        }
        Ok(())
    }

    /// Lower `TensorSliceVectorStore(base, offset, extent, value)` directly into
    /// width- and alignment-carrying KIR stores (`W2`, `W2+W1`, or `W4`).
    pub(super) fn tensor_slice_vector_store(
        &mut self,
        args: &[MirOperand],
    ) -> Result<(), LowerError> {
        let [base, offset_op, extent_op, value_op] = args else {
            return Err(internal(
                "a tensor slice vector store with other than four arguments",
            ));
        };
        let (buffer, extent) = self.slice_vector_buffer_and_extent(base, extent_op)?;
        let lanes = self.vector_operand_width(value_op, extent)?;
        let mut stored_lanes = Vec::with_capacity(usize::from(extent));
        for lane in lanes {
            stored_lanes.push(self.cell_store_value(&buffer.cell, lane)?);
        }
        let offset = self.operand(offset_op, Some(Carrier::Int))?;
        if !offset.carrier.is_int() {
            return Err(internal(
                "a tensor slice vector store offset that is not an integer",
            ));
        }
        let checked_bounds = self.bindings().policy.bounds.emits_checks();
        let offset = if checked_bounds {
            let count = self
                .bindings()
                .policy
                .bounds
                .count_of(&buffer.name)
                .cloned()
                .ok_or_else(|| {
                    not_yet("an unproven slice offset into a buffer of unknown length")
                })?;
            self.check_slice_bounds(offset, count, extent)
        } else {
            self.bind(offset)
        };
        let base_index = self.slab_index(&buffer.name, offset);
        let policy = buffer.cell.policy;
        if self.bindings().launch.mode.is_cooperative() && policy == StorePolicy::Trapping {
            return Err(not_yet(
                "a trapping tensor slice vector store in a cooperative launch",
            ));
        }
        match extent {
            2 => {
                let align = self.slice_vector_align(&buffer, &base_index);
                self.push(Stmt::Store {
                    target: Place::Buffer {
                        param: buffer.name,
                        index: Box::new(base_index),
                    },
                    value: Expr::Pack {
                        lanes: stored_lanes,
                    },
                    width: AccessWidth::W2,
                    policy,
                    align,
                });
            }
            3 => {
                let tail_index = self.slice_index_plus(&base_index, 2, checked_bounds);
                let tail_value = stored_lanes.pop().expect("3 stored lanes");
                let head_align = self.slice_vector_align(&buffer, &base_index);
                self.push(Stmt::Store {
                    target: Place::Buffer {
                        param: buffer.name.clone(),
                        index: Box::new(base_index),
                    },
                    value: Expr::Pack {
                        lanes: stored_lanes,
                    },
                    width: AccessWidth::W2,
                    policy,
                    align: head_align,
                });
                let tail_align = self.slice_vector_align(&buffer, &tail_index);
                self.push(Stmt::Store {
                    target: Place::Buffer {
                        param: buffer.name,
                        index: Box::new(tail_index),
                    },
                    value: tail_value,
                    width: AccessWidth::W1,
                    policy,
                    align: tail_align,
                });
            }
            4 => {
                let align = self.slice_vector_align(&buffer, &base_index);
                self.push(Stmt::Store {
                    target: Place::Buffer {
                        param: buffer.name,
                        index: Box::new(base_index),
                    },
                    value: Expr::Pack {
                        lanes: stored_lanes,
                    },
                    width: AccessWidth::W4,
                    policy,
                    align,
                });
            }
            _ => return Err(internal("extent checked to be in {2, 3, 4}")),
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "vector_test.rs"]
mod packed_vec3_tests;
