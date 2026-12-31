//! Operands, buffer/slot reads, coercions, and scalar unary/binary operations.
//!
//! Arithmetic stays exact on its 64-bit integer or `f32`/`f64` carrier; width
//! rules and overflow policies land only at stores and explicit conversions.

use super::decimal::is_numeric_literal;
use super::{Body, Buffer, Slot, Val};
use crate::LowerError;
use crate::lane::types::{
    Carrier, bits_width, carrier, half_float_format, impossible, internal, modular_width, not_yet,
    policy_float, resolve, rounds_f32,
};
use radix_kir::build::expr;
use radix_kir::ir::{ArithOp, CompareOp, Constant, MathFn, Rounding, StorePolicy, UnaryOp};
use radix_kir::param::AlignFact;
use radix_kir::range::Facts;
use radix_kir::types::AccessWidth;
use radix_kir::{Expr, FAULT_FATAL_BOUNDS, Place, ScalarType};
use radix_mir::{
    MirBinOp, MirConstant, MirOperand, MirOptionOp, MirPlace, MirPlaceBase, MirProjection, MirType,
    MirUnOp, MirValue, MirValueKind,
};
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeTable};

/// The largest binary32 value whose binary64 `exp` is finite: the runner
/// faults on an operand above it, and on nothing below.
pub(super) fn exp_overflow_limit() -> f32 {
    let mut limit = f64::MAX.ln() as f32;
    // `ln(f64::MAX)` rounds to a neighbour of the threshold: settle on it.
    while !f64::from(limit).exp().is_finite() {
        limit = f32::from_bits(limit.to_bits() - 1);
    }
    loop {
        let above = f32::from_bits(limit.to_bits() + 1);
        if !f64::from(above).exp().is_finite() {
            return limit;
        }
        limit = above;
    }
}

pub(super) fn int_const(value: i64) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value: i128::from(value),
    })
}

pub(super) fn uint_const(value: u64) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::U64,
        value: i128::from(value),
    })
}

/// The zero of an integer carrier.
pub(super) fn zero_int(carrier: Carrier) -> Expr {
    if carrier == Carrier::UInt {
        uint_const(0)
    } else {
        int_const(0)
    }
}

/// An integer read as the carrier's own type (`i64` for a signed integer,
/// `u64` for an unsigned one): a narrower integer is widened here, so every
/// integer value of the body has one type (a `select` needs both arms of one
/// type). Any other read is unchanged.
pub(super) fn exact(value: Expr, carrier: Carrier, scalar: ScalarType) -> Expr {
    if carrier.is_int() && scalar != carrier.scalar() {
        convert(value, carrier.scalar())
    } else {
        value
    }
}

pub(in crate::lane) fn convert(value: Expr, to: ScalarType) -> Expr {
    convert_with(value, to, StorePolicy::Plain)
}

pub(in crate::lane) fn convert_with(value: Expr, to: ScalarType, policy: StorePolicy) -> Expr {
    Expr::Convert {
        value: Box::new(value),
        to,
        policy,
        rounding: Rounding::NearestEven,
    }
}

/// Whether `ty` is an unsigned integer narrower than 64 bits (a plain sized numeric, not a
/// modular or saturating word): its values are never negative and below `2^32`.
pub(super) fn narrow_unsigned(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(resolve(types, ty)),
        Type::SizedNumeric(
            Primitive::Int,
            NumericWidth::U8 | NumericWidth::U16 | NumericWidth::U32
        )
    )
}

pub(super) fn compare_op(op: MirBinOp) -> Option<CompareOp> {
    Some(match op {
        MirBinOp::Eq => CompareOp::Eq,
        MirBinOp::NotEq => CompareOp::Ne,
        MirBinOp::Lt => CompareOp::Lt,
        MirBinOp::Gt => CompareOp::Gt,
        MirBinOp::LtEq => CompareOp::Le,
        MirBinOp::GtEq => CompareOp::Ge,
        _ => return None,
    })
}

fn int_arith_op(op: MirBinOp, modular: bool) -> Result<ArithOp, LowerError> {
    let arith = match op {
        MirBinOp::Add => ArithOp::Add,
        MirBinOp::Sub => ArithOp::Sub,
        MirBinOp::Mul => ArithOp::Mul,
        MirBinOp::Div => ArithOp::Div,
        MirBinOp::Mod => ArithOp::Rem,
        MirBinOp::BitAnd => ArithOp::BitAnd,
        MirBinOp::BitOr => ArithOp::BitOr,
        MirBinOp::BitXor => ArithOp::BitXor,
        MirBinOp::Shl => ArithOp::Shl,
        MirBinOp::Shr => ArithOp::Shr,
        other => return Err(not_yet(format!("the integer operation {other:?}"))),
    };
    // A modular word is a ring: its sum, difference, product and left shift
    // are reduced at the store, so an intermediate past 64 bits is not a
    // fault and the 64-bit reduction is the same residue. The type checker
    // keeps word typing only for a chain a reducing store ends, so nothing
    // observes the value in between.
    if modular {
        Ok(match arith {
            ArithOp::Add => ArithOp::WrapAdd,
            ArithOp::Sub => ArithOp::WrapSub,
            ArithOp::Mul => ArithOp::WrapMul,
            ArithOp::Shl => ArithOp::WrapShl,
            other => other,
        })
    } else {
        Ok(arith)
    }
}

fn bool_binary(op: MirBinOp, a: Val, b: Val) -> Result<Val, LowerError> {
    let expr = match op {
        MirBinOp::And | MirBinOp::BitAnd => expr::and(a.expr, b.expr),
        MirBinOp::Or | MirBinOp::BitOr => expr::or(a.expr, b.expr),
        MirBinOp::Eq => expr::eq(a.expr, b.expr),
        MirBinOp::NotEq => expr::ne(a.expr, b.expr),
        other => return Err(not_yet(format!("the flag operation {other:?}"))),
    };
    Ok(Val {
        expr,
        carrier: Carrier::Bool,
    })
}

impl Body<'_> {
    // ---- operands & reads -------------------------------------------------------

    /// The flat index a tensor projection names, as an integer. When the body
    /// writes its own bounds checks, an index the checker did not prove in
    /// range is bound once and checked against the buffer's element count: an
    /// index outside `0..count` is [`FAULT_FATAL_BOUNDS`] with the index as
    /// detail. Unsafe GPU kernels omit this guard.
    pub(super) fn index_of(
        &mut self,
        buffer: &Buffer,
        projection: &MirProjection,
    ) -> Result<Val, LowerError> {
        let operand = projection
            .index_operand()
            .ok_or_else(|| internal("a tensor projection that is not an index"))?;
        let index = self.operand(operand, Some(Carrier::Int))?;
        if !index.carrier.is_int() {
            return Err(internal("a tensor index that is not an integer"));
        }
        if projection.is_proven_index() || !self.bindings().policy.bounds.emits_checks() {
            return Ok(index);
        }
        let count = self
            .bindings()
            .policy
            .bounds
            .count_of(&buffer.name)
            .cloned()
            .ok_or_else(|| not_yet("an unproven index into a buffer of unknown length"))?;
        Ok(self.check_index_bounds(index, count))
    }

    pub(super) fn check_index_bounds(&mut self, index: Val, count: Expr) -> Val {
        let index = self.bind(index);
        // An unsigned index is never negative and meets the count as an
        // unsigned value; a signed one needs both limits.
        if index.carrier != Carrier::UInt {
            self.fault_with(
                Expr::compare(CompareOp::Lt, index.expr.clone(), int_const(0)),
                FAULT_FATAL_BOUNDS,
                Some(index.expr.clone()),
            );
        }
        let limit = if index.carrier == Carrier::UInt {
            convert(count, ScalarType::U64)
        } else {
            count
        };
        self.fault_with(
            Expr::compare(CompareOp::Ge, index.expr.clone(), limit),
            FAULT_FATAL_BOUNDS,
            Some(index.expr.clone()),
        );
        index
    }

    /// Remap a global flat element index into partition-local storage by
    /// subtracting the buffer's `SlabOrigin` word (lane 0) when present.
    /// Runs after logical bounds checking so faults still report global indices.
    pub(super) fn slab_index(&self, buffer: &str, index: Val) -> Expr {
        if !self.bindings().launch.slab_origins.contains(buffer) {
            return index.expr;
        }
        let origin = Expr::Extract {
            vector: Box::new(Expr::SlabOriginOf(buffer.to_owned())),
            lane: 0,
        };
        let target = if index.carrier == Carrier::UInt {
            ScalarType::U64
        } else {
            ScalarType::I64
        };
        // The index was bounds-checked non-negative above, and a partition's
        // slab origin is the first global index it owns, so the difference is
        // exact. Wrapping keeps a target that refuses plain `i64` subtraction
        // (the width of a signed index) from refusing the spanned launch for a
        // remap its unspanned launch does not make.
        Expr::arith(ArithOp::WrapSub, index.expr, convert(origin, target))
    }

    /// Lower an operand. `hint` types a literal that has no type of its own.
    pub(super) fn operand(
        &mut self,
        operand: &MirOperand,
        hint: Option<Carrier>,
    ) -> Result<Val, LowerError> {
        match operand {
            MirOperand::Constant(constant) => self.constant(constant, hint),
            MirOperand::Value(id) => self
                .scalars
                .values
                .get(id)
                .cloned()
                .ok_or_else(|| internal("a value read before it is defined")),
            MirOperand::Temp(temp) => self.read_slot(&MirPlace::temp(*temp)),
            MirOperand::Place(place) => self.read_place(place),
        }
    }

    fn constant(&self, constant: &MirConstant, hint: Option<Carrier>) -> Result<Val, LowerError> {
        match constant {
            MirConstant::Bool(value) => Ok(Val {
                expr: Expr::Const(Constant::Bool(*value)),
                carrier: Carrier::Bool,
            }),
            // An arithmetic literal MIR joined to a `d64`: its integer is the
            // scale-8 mantissa.
            MirConstant::Int(value) if matches!(hint, Some(Carrier::D64 | Carrier::Wide)) => {
                Ok(Val {
                    expr: int_const(*value),
                    carrier: Carrier::D64,
                })
            }
            MirConstant::Int(value) => match hint {
                Some(Carrier::F32) => Ok(Val {
                    expr: Expr::Const(Constant::Float {
                        ty: ScalarType::F32,
                        value: *value as f64,
                    }),
                    carrier: Carrier::F32,
                }),
                Some(Carrier::F64) => Ok(Val {
                    expr: Expr::Const(Constant::Float {
                        ty: ScalarType::F64,
                        value: *value as f64,
                    }),
                    carrier: Carrier::F64,
                }),
                Some(Carrier::UInt) if *value >= 0 => Ok(Val {
                    expr: uint_const(u64::try_from(*value).unwrap_or(0)),
                    carrier: Carrier::UInt,
                }),
                _ => Ok(Val {
                    expr: int_const(*value),
                    carrier: Carrier::Int,
                }),
            },
            MirConstant::UInt(value) => match (hint, i64::try_from(*value)) {
                (Some(Carrier::F32), _) => Ok(Val {
                    expr: Expr::Const(Constant::Float {
                        ty: ScalarType::F32,
                        value: *value as f64,
                    }),
                    carrier: Carrier::F32,
                }),
                (Some(Carrier::F64), _) => Ok(Val {
                    expr: Expr::Const(Constant::Float {
                        ty: ScalarType::F64,
                        value: *value as f64,
                    }),
                    carrier: Carrier::F64,
                }),
                (Some(Carrier::Int), Ok(value)) => Ok(Val {
                    expr: int_const(value),
                    carrier: Carrier::Int,
                }),
                _ => Ok(Val {
                    expr: uint_const(*value),
                    carrier: Carrier::UInt,
                }),
            },
            MirConstant::Float(value) => match hint {
                Some(Carrier::F32) => Ok(Val {
                    expr: Expr::Const(Constant::Float {
                        ty: ScalarType::F32,
                        value: *value,
                    }),
                    carrier: Carrier::F32,
                }),
                _ => Ok(Val {
                    expr: Expr::Const(Constant::Float {
                        ty: ScalarType::F64,
                        value: *value,
                    }),
                    carrier: Carrier::F64,
                }),
            },
            other => Err(not_yet(format!("a constant {other:?}"))),
        }
    }

    fn read_slot(&mut self, place: &MirPlace) -> Result<Val, LowerError> {
        if let MirPlaceBase::Local(local) = place.base {
            if let Some(lane) = self.scalars.lane_vars.get(&local) {
                return Ok(lane.clone());
            }
            if let Some(scalar) = self.bindings().params.scalars.get(&local) {
                return Ok(Val {
                    expr: exact(
                        Expr::ScalarOf(scalar.name.clone()),
                        scalar.carrier,
                        scalar.scalar,
                    ),
                    carrier: scalar.carrier,
                });
            }
            if self.bindings().buffers.map.contains_key(&(local, None))
                || self.views.contains_key(&Slot::Local(local))
            {
                return Err(not_yet("a tensor used as a value"));
            }
        }
        if let MirPlaceBase::Temp(temp) = place.base
            && self.consts.is_array_temp(temp)
        {
            return Err(not_yet("an array aggregate construction"));
        }
        if self.is_private_tensor_place(place) {
            return Err(not_yet("a lane-local tensor used as a value"));
        }
        let (slot, ty) = self.slot_of(place)?;
        let (var, carrier) = self.slot(slot, ty)?;
        // A trapping policy-float local holds only finite values: every store
        // into it checked (see `slot_value_unchecked`). A temporary is an
        // intermediate whose stores never check, and a scalar parameter's
        // value is the host's, so neither is a fact.
        if matches!(slot, Slot::Local(_))
            && let Some((FloatPolicy::Trapping, _)) = policy_float(self.types(), ty)
        {
            self.facts.finite_vars.insert(var);
        }
        Ok(Val {
            expr: Expr::Var(var),
            carrier,
        })
    }

    fn read_place(&mut self, place: &MirPlace) -> Result<Val, LowerError> {
        if let Some(member) = self.read_pair_member(place)? {
            return Ok(member);
        }
        if let Some(field) = self.read_record_cell_place(place)? {
            return Ok(field);
        }
        if let Some(field) = self.read_record_field(place)? {
            return Ok(field);
        }
        if place.projections.is_empty() {
            return self.read_slot(place);
        }
        if self.is_lane_place(place) {
            return self.read_lane(place);
        }
        if let Some(private) = self.private_tensor_of(place)? {
            return self.read_private_place(private, &place.projections);
        }
        let Some((buffer, projections)) = self.buffer_for_place(place) else {
            return Err(not_yet("a read through a place projection"));
        };
        let slot = match place.base {
            MirPlaceBase::Local(local) => Slot::Local(local),
            MirPlaceBase::Temp(temp) => Slot::Temp(temp),
        };
        let view = self.strided_views.get(&slot).cloned();
        self.read_buffer_place(buffer, projections, view.as_ref())
    }

    fn read_private_place(
        &mut self,
        private: super::tensor::PrivateTensor,
        projections: &[MirProjection],
    ) -> Result<Val, LowerError> {
        let index = self.private_linear_index(&private, projections, false)?;
        Ok(Val {
            expr: exact(
                Expr::Load {
                    from: Place::Private {
                        array: private.name,
                        index: Box::new(index.expr),
                    },
                    width: AccessWidth::W1,
                    align: AlignFact::Element,
                },
                private.cell.carrier,
                private.cell.scalar,
            ),
            carrier: private.cell.carrier,
        })
    }

    fn read_buffer_place(
        &mut self,
        buffer: Buffer,
        projections: &[MirProjection],
        view: Option<&radix_mir::MirStridedView>,
    ) -> Result<Val, LowerError> {
        if projections.is_empty() {
            return Err(not_yet("a tensor used as a value"));
        }
        let [projection] = projections else {
            return Err(not_yet("a tensor read through more than one projection"));
        };
        let index = self.index_of(&buffer, projection)?;
        if let Some(view) = view {
            let count = view.dims().iter().product::<u64>();
            let index =
                if !projection.is_proven_index() && !self.bindings().policy.bounds.is_unchecked() {
                    self.check_index_bounds(index, int_const(count as i64))
                } else {
                    index
                };
            // The logical index can itself load a tensor cell; evaluate it once
            // before using its digits in more than one physical-axis term.
            let index = self.bind(index);
            self.facts.reads.record(&buffer.name, &index.expr, false);
            let constant = |n: u64| {
                if index.carrier == Carrier::UInt {
                    uint_const(n)
                } else {
                    int_const(n as i64)
                }
            };
            let mut remaining = index.expr;
            let mut physical = constant(view.offset());
            for (&dim, &stride) in view.dims().iter().zip(view.strides()).rev() {
                let coordinate = expr::rem(remaining.clone(), constant(dim));
                remaining = expr::div(remaining, constant(dim));
                physical = expr::add(physical, expr::mul(coordinate, constant(stride)));
            }
            let index = self.slab_index(
                &buffer.name,
                Val {
                    expr: physical,
                    carrier: index.carrier,
                },
            );
            return Ok(Val {
                expr: exact(
                    Expr::Load {
                        from: Place::Buffer {
                            param: buffer.name,
                            index: Box::new(index),
                        },
                        width: AccessWidth::W1,
                        align: AlignFact::Element,
                    },
                    buffer.cell.carrier,
                    buffer.cell.scalar,
                ),
                carrier: buffer.cell.carrier,
            });
        }
        self.capture_proven_index_temp(projection, &index);
        let read_proven =
            projection.is_proven_index() || self.bindings().policy.bounds.is_unchecked();
        self.facts
            .reads
            .record(&buffer.name, &index.expr, read_proven);
        let index = if projection.is_proven_index() {
            self.mark_proven(index)?
        } else {
            index
        };
        if let Some(packed) = buffer.packed.clone() {
            // A bit-packed element decodes from the word buffer (see
            // `packed`): the flat element index is the decode's input. The
            // slab remap never applies: it is bound only for written-only
            // buffers, and a packed parameter is read-only.
            return self.packed_read(&packed, &buffer.name, index);
        }
        let index = self.slab_index(&buffer.name, index);
        let read = Val {
            expr: exact(
                Expr::Load {
                    from: Place::Buffer {
                        param: buffer.name,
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
        // (by the legalizer's expansion, or the cooperative split). The load
        // is bound once and its variable carries the fact to an extremum.
        if buffer.cell.policy == StorePolicy::Trapping && buffer.cell.carrier.is_float() {
            let bound = self.bind(read);
            if let Expr::Var(var) = bound.expr {
                self.facts.finite_vars.insert(var);
            }
            return Ok(bound);
        }
        Ok(read)
    }

    /// Convert `value` to `to`. Only the conversions MIR leaves implicit are
    /// admitted: an integer into a float (one rounding, as the reference runner
    /// does), and a float to another float width.
    pub(super) fn coerce(&mut self, value: Val, to: Carrier) -> Result<Expr, LowerError> {
        self.coerce_with(value, to, StorePolicy::Plain)
    }

    /// As [`Self::coerce`]; an integer moving between the signed and unsigned
    /// carrier lands under `policy` (a value outside the target carrier
    /// reduces, clamps or is a fatal status).
    pub(super) fn coerce_with(
        &mut self,
        value: Val,
        to: Carrier,
        policy: StorePolicy,
    ) -> Result<Expr, LowerError> {
        if value.carrier == to {
            return Ok(value.expr);
        }
        match (value.carrier, to) {
            (Carrier::D64, Carrier::Wide) => Ok(self.to_wide(value)?.expr),
            (Carrier::Wide, Carrier::D64) => Ok(self.to_stored(value)?.expr),
            (Carrier::Int | Carrier::UInt, Carrier::F64) => {
                Ok(convert(value.expr, ScalarType::F64))
            }
            (Carrier::Int | Carrier::UInt, Carrier::F32) => {
                Ok(convert(value.expr, ScalarType::F32))
            }
            (Carrier::Int, Carrier::UInt) => Ok(convert_with(value.expr, ScalarType::U64, policy)),
            (Carrier::UInt, Carrier::Int) => Ok(convert_with(value.expr, ScalarType::I64, policy)),
            (Carrier::F32, Carrier::F64) => Ok(convert(value.expr, ScalarType::F64)),
            (Carrier::F64, Carrier::F32) => Ok(convert(value.expr, ScalarType::F32)),
            (from, to) => Err(not_yet(format!(
                "an implicit conversion {from:?} to {to:?}"
            ))),
        }
    }

    // ---- values & arithmetic ----------------------------------------------------

    pub(super) fn value(
        &mut self,
        value: &MirValue,
        hint: Option<Carrier>,
    ) -> Result<Val, LowerError> {
        match &value.kind {
            MirValueKind::Operand(operand) => self.operand(operand, hint),
            MirValueKind::TensorExtent { tensor, axis } => self.extent(tensor, *axis),
            MirValueKind::Unary { op, operand } => self.unary(*op, operand, value.ty),
            MirValueKind::Binary { op, lhs, rhs } => self.binary(*op, lhs, rhs, value.ty),
            // A coalesce whose primary is already a plain value has no absence to test: the
            // value is the result. An optional primary has no KIR carrier here.
            MirValueKind::Option(MirOptionOp::Coalesce { value: primary, .. }) => {
                if self.operand_is_optional(primary)? {
                    return Err(not_yet("a coalesce over an optional value"));
                }
                self.operand(primary, hint)
            }
            MirValueKind::Option(_) => Err(not_yet("a nullable value")),
            MirValueKind::Closure(_) => Err(not_yet("a closure value")),
        }
    }

    /// Whether `operand` has an optional type. A constant is optional only when it is `nihil`;
    /// a computed value's type is not tracked here, so it is refused rather than assumed.
    fn operand_is_optional(&self, operand: &MirOperand) -> Result<bool, LowerError> {
        let ty = match operand {
            MirOperand::Constant(MirConstant::Nil) => return Ok(true),
            MirOperand::Constant(_) => return Ok(false),
            MirOperand::Place(place) => self.place_type(place)?,
            MirOperand::Temp(temp) => self
                .function()
                .temp_ty(*temp)
                .ok_or_else(|| internal("a temporary the function does not declare"))?,
            MirOperand::Value(_) => return Err(not_yet("a coalesce of a computed optional")),
        };
        Ok(matches!(
            self.types().get(resolve(self.types(), ty)),
            Type::Option(_)
        ))
    }

    fn extent(&mut self, tensor: &MirOperand, axis: u32) -> Result<Val, LowerError> {
        let MirOperand::Place(place) = tensor else {
            return Err(internal(
                "the extent of a value that is not a tensor parameter",
            ));
        };
        let MirPlaceBase::Local(local) = place.base else {
            return Err(not_yet("the extent of a temporary"));
        };
        let field = match place.projections.as_slice() {
            [] => None,
            [MirProjection::Field(field)] => Some(*field),
            _ => {
                return Err(internal(
                    "the extent of a value that is not a tensor parameter",
                ));
            }
        };
        let buffer = self
            .bindings()
            .buffers
            .map
            .get(&(local, field))
            .ok_or_else(|| internal("the extent of a value that is not a tensor parameter"))?;
        // target: KIR tensor axes are a u8
        let axis = u8::try_from(axis).map_err(|_| impossible("a tensor axis above 255"))?;
        if !self
            .bindings()
            .buffers
            .extents
            .contains(&(buffer.name.clone(), axis))
        {
            return Err(internal("a tensor extent the signature does not bind"));
        }
        let source_ty = radix_mir::class_param::resource_tensor_type(
            Some(local),
            field,
            self.function(),
            self.kernel().context,
        )
        .ok_or_else(|| internal("a tensor extent whose parameter has no type"))?;
        // The index-domain proof keys extents by buffer name; same-axis
        // parameters must share one name for its dispatch bound to apply.
        let domain_binding = self
            .kernel()
            .domain
            .and_then(|domain| {
                self.kernel()
                    .signature
                    .resources_by_binding()
                    .filter(|resource| {
                        matches!(
                            resource.kind,
                            radix_mir::MirKernelResourceKind::StorageBuffer
                        )
                    })
                    .nth(domain)
            })
            .map(|resource| super::super::param_name(resource.binding));
        let extent_buffer = self
            .bindings()
            .buffers
            .map
            .iter()
            .filter_map(|(&(candidate_local, candidate_field), candidate)| {
                let candidate_ty = radix_mir::class_param::resource_tensor_type(
                    Some(candidate_local),
                    candidate_field,
                    self.function(),
                    self.kernel().context,
                )?;
                (crate::lane::same_axes(self.types(), source_ty, candidate_ty)
                    && self
                        .bindings()
                        .buffers
                        .extents
                        .contains(&(candidate.name.clone(), axis)))
                .then_some(candidate.name.as_str())
            })
            .min_by_key(|name| (domain_binding.as_deref() != Some(*name), *name))
            .unwrap_or(&buffer.name);
        Ok(Val {
            expr: convert(expr::extent_of(extent_buffer, axis), ScalarType::I64),
            carrier: Carrier::Int,
        })
    }

    fn unary(&mut self, op: MirUnOp, operand: &MirOperand, ty: MirType) -> Result<Val, LowerError> {
        if super::super::types::param_float_format(self.types(), ty).is_some()
            || radix_mir::local_ty::operand_ty(self.function(), operand)
                .and_then(|ty| super::super::types::param_float_format(self.types(), ty))
                .is_some()
        {
            return Err(not_yet("unary operation on a parameterized float"));
        }
        let value = self.operand(operand, carrier(self.types(), ty).ok())?;
        match (op, value.carrier) {
            (MirUnOp::Neg, Carrier::Int | Carrier::UInt)
                if modular_width(self.types(), ty).is_some() =>
            {
                Ok(Val {
                    expr: Expr::arith(ArithOp::WrapSub, zero_int(value.carrier), value.expr),
                    carrier: value.carrier,
                })
            }
            (MirUnOp::Neg, Carrier::D64 | Carrier::Wide) => self.decimal_negate(value),
            (MirUnOp::Neg, Carrier::Int | Carrier::UInt | Carrier::F32 | Carrier::F64) => {
                let negated = Val {
                    expr: Expr::Unary(UnaryOp::Neg, Box::new(value.expr)),
                    carrier: value.carrier,
                };
                if matches!(operand, MirOperand::Constant(_)) {
                    self.round_result(negated, ty)
                } else {
                    Ok(negated)
                }
            }
            (MirUnOp::Not, Carrier::Bool) => Ok(Val {
                expr: Expr::Unary(UnaryOp::Not, Box::new(value.expr)),
                carrier: Carrier::Bool,
            }),
            // The number-domain complement: -x - 1.
            (MirUnOp::BitNot, Carrier::Int) => Ok(Val {
                expr: expr::sub(int_const(-1), value.expr),
                carrier: Carrier::Int,
            }),
            // The complement of raw bits flips exactly the type's width.
            (MirUnOp::BitNot, Carrier::UInt) if bits_width(self.types(), ty).is_some() => {
                let width = bits_width(self.types(), ty).unwrap_or(64);
                Ok(self.bits_not(value, width))
            }
            // The complement of a modular word is the ring's: all ones minus x.
            (MirUnOp::BitNot, Carrier::UInt) if modular_width(self.types(), ty).is_some() => {
                Ok(Val {
                    expr: Expr::arith(ArithOp::WrapSub, uint_const(u64::MAX), value.expr),
                    carrier: Carrier::UInt,
                })
            }
            (MirUnOp::Sqrt, Carrier::F32 | Carrier::F64) => self.unary_sqrt(value, ty),
            // An `f32` operand and result is the target's own `f32` function on
            // every target (a kernel rounds at its declared width), a
            // transcendental within the kernel tolerance, with the runner's
            // domain and finiteness checks stated on the binary32 value that
            // decides them.
            (MirUnOp::Exp | MirUnOp::Log, Carrier::F32)
                if self.bindings().policy.narrow_f32_transcendentals
                    && (rounds_f32(self.types(), ty)
                        || half_float_format(self.types(), ty).is_some()) =>
            {
                let computed = self.narrow_exp_log(op, value)?;
                self.round_result(computed, ty)
            }
            (MirUnOp::Exp | MirUnOp::Log, Carrier::F32 | Carrier::F64) => {
                self.wide_exp_log(op, value, ty)
            }
            (op, carrier) => Err(not_yet(format!(
                "the unary operation {op:?} on {carrier:?}"
            ))),
        }
    }

    fn unary_sqrt(&mut self, value: Val, ty: MirType) -> Result<Val, LowerError> {
        let value = self.bind(value);
        let narrow = value.carrier == Carrier::F32
            && (rounds_f32(self.types(), ty) || half_float_format(self.types(), ty).is_some());
        let operand = if narrow {
            value
        } else {
            Val {
                expr: self.coerce(value, Carrier::F64)?,
                carrier: Carrier::F64,
            }
        };
        let operand = self.bind(operand);
        // The runner refuses a negative or NaN operand.
        let zero = self.zero_of(operand.carrier);
        self.fault_if(Expr::Unary(
            UnaryOp::Not,
            Box::new(expr::ge(operand.expr.clone(), zero)),
        ));
        let root = Val {
            expr: expr::math1(MathFn::Sqrt, operand.expr),
            carrier: operand.carrier,
        };
        self.round_result(root, ty)
    }

    fn wide_exp_log(&mut self, op: MirUnOp, value: Val, ty: MirType) -> Result<Val, LowerError> {
        let wide_expr = self.coerce(value, Carrier::F64)?;
        let wide = self.bind(Val {
            expr: wide_expr,
            carrier: Carrier::F64,
        });
        if op == MirUnOp::Log {
            self.fault_if(Expr::Unary(
                UnaryOp::Not,
                Box::new(expr::gt(wide.expr.clone(), self.zero_of(Carrier::F64))),
            ));
        }
        let func = if op == MirUnOp::Exp {
            MathFn::Exp
        } else {
            MathFn::Log
        };
        let computed = self.bind(Val {
            expr: expr::math1(func, wide.expr),
            carrier: Carrier::F64,
        });
        // The result must be finite, like the runner's `is_finite`.
        let infinity = Expr::Const(Constant::Float {
            ty: ScalarType::F64,
            value: f64::INFINITY,
        });
        self.fault_if(Expr::Unary(
            UnaryOp::Not,
            Box::new(expr::lt(
                expr::math1(MathFn::Abs, computed.expr.clone()),
                infinity,
            )),
        ));
        self.round_result(computed, ty)
    }

    /// `exp` or `ln` of a binary32 value into an `f32`, without binary64.
    ///
    /// Every target takes this path: a kernel rounds at its declared width
    /// (operator ruling 2026-11-21), so the binary64 form has no bits a
    /// binary32 evaluation must reproduce.
    ///
    /// The runner computes in binary64, faults on a domain error (`ln` of a
    /// value that is not above zero) or a non-finite result, and rounds the
    /// result to binary32. Each check is decided by the binary32 operand
    /// alone, since a binary32 value is exact in binary64:
    ///
    /// * `ln`: the operand must be above zero (a NaN is not); the binary64
    ///   result of a finite positive operand is finite, and of positive
    ///   infinity infinite, which the binary32 result shows the same way, so
    ///   the finiteness check reads the binary32 result;
    /// * `exp`: the binary64 result is finite exactly when the operand is at
    ///   most [`exp_overflow_limit`] (a NaN is not). A result above the
    ///   binary32 range is finite in binary64 and rounds to infinity, so the
    ///   check is on the operand, never on the binary32 result.
    fn narrow_exp_log(&mut self, op: MirUnOp, value: Val) -> Result<Val, LowerError> {
        let operand = self.bind(value);
        let f32_const = |value: f32| {
            Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value: f64::from(value),
            })
        };
        if op == MirUnOp::Log {
            self.fault_if(Expr::Unary(
                UnaryOp::Not,
                Box::new(expr::gt(operand.expr.clone(), self.zero_of(Carrier::F32))),
            ));
        } else {
            self.fault_if(Expr::Unary(
                UnaryOp::Not,
                Box::new(Expr::compare(
                    CompareOp::Le,
                    operand.expr.clone(),
                    f32_const(exp_overflow_limit()),
                )),
            ));
        }
        let func = if op == MirUnOp::Exp {
            MathFn::Exp
        } else {
            MathFn::Log
        };
        let computed = self.bind(Val {
            expr: expr::math1(func, operand.expr),
            carrier: Carrier::F32,
        });
        if op == MirUnOp::Log {
            self.fault_if(Expr::Unary(
                UnaryOp::Not,
                Box::new(expr::lt(
                    expr::math1(MathFn::Abs, computed.expr.clone()),
                    f32_const(f32::INFINITY),
                )),
            ));
        }
        Ok(computed)
    }

    pub(super) fn zero_of(&self, carrier: Carrier) -> Expr {
        match carrier {
            Carrier::F32 => Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value: 0.0,
            }),
            _ => Expr::Const(Constant::Float {
                ty: ScalarType::F64,
                value: 0.0,
            }),
        }
    }

    /// A computed float result rounds to binary32 when its type is `f32`, or
    /// to binary16 / bfloat16 when its type is `f16` / `bf16`.
    pub(super) fn round_result(&mut self, value: Val, ty: MirType) -> Result<Val, LowerError> {
        if let Some(format) = half_float_format(self.types(), ty) {
            let expr = self.coerce(value, Carrier::F32)?;
            Ok(Val {
                expr: expr::float_from_bits(expr::float_to_bits(expr, format), format),
                carrier: Carrier::F32,
            })
        } else if value.carrier == Carrier::F64 && rounds_f32(self.types(), ty) {
            Ok(Val {
                expr: convert(value.expr, ScalarType::F32),
                carrier: Carrier::F32,
            })
        } else {
            Ok(value)
        }
    }

    fn binary_operands(
        &mut self,
        lhs: &MirOperand,
        rhs: &MirOperand,
        comparison: bool,
        ty: MirType,
    ) -> Result<(Val, Val), LowerError> {
        // A literal takes the type of its peer. A numeric literal compared with
        // a decimal is left unscaled by MIR: it is read as the number it is.
        let (a, b) =
            if matches!(lhs, MirOperand::Constant(_)) && !matches!(rhs, MirOperand::Constant(_)) {
                let b = self.operand(rhs, None)?;
                let a = self.binary_peer_operand(lhs, b.carrier, comparison)?;
                (a, b)
            } else {
                let a = self.operand(lhs, None)?;
                let b = self.binary_peer_operand(rhs, a.carrier, comparison)?;
                (a, b)
            };
        if comparison || half_float_format(self.types(), ty).is_none() {
            return Ok((a, b));
        }
        let a = if matches!(lhs, MirOperand::Constant(_)) {
            self.round_result(a, ty)?
        } else {
            a
        };
        let b = if matches!(rhs, MirOperand::Constant(_)) {
            self.round_result(b, ty)?
        } else {
            b
        };
        Ok((a, b))
    }

    fn binary_peer_operand(
        &mut self,
        operand: &MirOperand,
        peer: Carrier,
        comparison: bool,
    ) -> Result<Val, LowerError> {
        if comparison && peer.is_decimal() && is_numeric_literal(operand) {
            self.decimal_literal(operand)
        } else {
            self.operand(operand, Some(peer))
        }
    }

    fn binary(
        &mut self,
        op: MirBinOp,
        lhs: &MirOperand,
        rhs: &MirOperand,
        ty: MirType,
    ) -> Result<Val, LowerError> {
        if super::super::types::param_float_format(self.types(), ty).is_some()
            || [lhs, rhs].iter().any(|operand| {
                radix_mir::local_ty::operand_ty(self.function(), operand)
                    .and_then(|ty| super::super::types::param_float_format(self.types(), ty))
                    .is_some()
            })
        {
            return Err(not_yet("binary operation on a parameterized float"));
        }
        let op = op.without_word_route();
        let comparison = compare_op(op).is_some();
        let (a, b) = self.binary_operands(lhs, rhs, comparison, ty)?;
        let a = self.bind(a);
        let b = self.bind(b);
        match (a.carrier, b.carrier) {
            (x, y) if x.is_decimal() && y.is_decimal() => self.decimal_binary(op, a, b),
            (x, y) if x.is_int() && y.is_int() => self.int_binary(op, a, b, ty),
            (x, y) if x.is_float() && y.is_float() => self.float_binary(op, a, b, ty),
            (Carrier::Bool, Carrier::Bool) => bool_binary(op, a, b),
            (i, f) | (f, i) if i.is_int() && f.is_float() => self.mixed_int_float_compare(op, a, b),
            (x, y) => Err(not_yet(format!("mixed operands {x:?} and {y:?}"))),
        }
    }

    fn mixed_int_float_compare(&mut self, op: MirBinOp, a: Val, b: Val) -> Result<Val, LowerError> {
        let Some(compare) = compare_op(op) else {
            return Err(not_yet(format!("mixed integer and float {op:?}")));
        };
        let a = self.coerce(a, Carrier::F64)?;
        let b = self.coerce(b, Carrier::F64)?;
        Ok(Val {
            expr: Expr::compare(compare, a, b),
            carrier: Carrier::Bool,
        })
    }

    /// The two operands of a binary form: a literal takes the type of its peer.
    pub(super) fn peer_operands(
        &mut self,
        lhs: &MirOperand,
        rhs: &MirOperand,
    ) -> Result<(Val, Val), LowerError> {
        if matches!(lhs, MirOperand::Constant(_)) && !matches!(rhs, MirOperand::Constant(_)) {
            let b = self.operand(rhs, None)?;
            let a = self.operand(lhs, Some(b.carrier))?;
            Ok((a, b))
        } else {
            let a = self.operand(lhs, None)?;
            let b = self.operand(rhs, Some(a.carrier))?;
            Ok((a, b))
        }
    }

    fn select_int_binary_carrier(&self, op: MirBinOp, lhs: Carrier, ty: MirType) -> Carrier {
        // One carrier for the operation: a shift count follows the shifted
        // value, anything else the result's own type.
        if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
            return lhs;
        }
        if matches!(op, MirBinOp::Add | MirBinOp::Mul) && narrow_unsigned(self.types(), ty) {
            // Operands of a narrow unsigned type are never negative, so their sum and product
            // are exact on the unsigned carrier, which reaches `2^64 - 1`: a product of two
            // 32-bit words passes the signed carrier's `2^63 - 1`. Math is exact in the ether
            // and the width applies at the store, so it must not fail here.
            return Carrier::UInt;
        }
        carrier(self.types(), ty)
            .ok()
            .filter(|carrier| carrier.is_int())
            .unwrap_or(lhs)
    }

    fn check_int_div_faults(&mut self, arith: ArithOp, want: Carrier, a: &Val, b: &Val) {
        if matches!(arith, ArithOp::Div | ArithOp::Rem)
            && !Facts::standalone().proven_nonzero(&b.expr)
        {
            self.fault_if(expr::eq(b.expr.clone(), zero_int(want)));
        }
        // The quotient of the lowest `i64` by `-1` is not an `i64`: a fault,
        // as on the host. Its remainder is `0`, and no other divisor reaches it.
        if arith == ArithOp::Div
            && want == Carrier::Int
            && !matches!(&b.expr, Expr::Const(Constant::Int { value, .. }) if *value != -1)
        {
            self.fault_if(expr::and(
                expr::eq(b.expr.clone(), int_const(-1)),
                expr::eq(a.expr.clone(), int_const(i64::MIN)),
            ));
        }
    }

    fn int_binary(&mut self, op: MirBinOp, a: Val, b: Val, ty: MirType) -> Result<Val, LowerError> {
        if let Some(compare) = compare_op(op) {
            // The printer compares a signed and an unsigned integer exactly.
            return Ok(Val {
                expr: Expr::compare(compare, a.expr, b.expr),
                carrier: Carrier::Bool,
            });
        }
        // Raw bits act at their own width.
        if let Some(width) = bits_width(self.types(), ty) {
            return self.bits_binary(op, a, b, width);
        }
        // A negative shift count is a fault in KIR; the lowering states it so a
        // printer without a fault of its own only has to keep the shift defined.
        // The count is read as the signed number it is, before it meets the
        // shifted value's carrier.
        let b = if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
            let b = self.bind(b);
            if b.carrier == Carrier::Int
                && !matches!(&b.expr, Expr::Const(Constant::Int { value, .. }) if *value >= 0)
            {
                self.fault_if(expr::lt(b.expr.clone(), int_const(0)));
            }
            b
        } else {
            b
        };
        let want = self.select_int_binary_carrier(op, a.carrier, ty);
        // An operand changes carrier exactly; the destination's policy applies
        // at the store, never to an operand before the operation.
        let a = Val {
            expr: self.coerce_with(a, want, StorePolicy::Plain)?,
            carrier: want,
        };
        let b = Val {
            expr: self.coerce_with(b, want, StorePolicy::Plain)?,
            carrier: want,
        };
        let modular = modular_width(self.types(), ty).is_some();
        let arith = int_arith_op(op, modular)?;
        self.check_int_div_faults(arith, want, &a, &b);
        Ok(Val {
            expr: Expr::arith(arith, a.expr, b.expr),
            carrier: want,
        })
    }

    fn float_binary(
        &mut self,
        op: MirBinOp,
        a: Val,
        b: Val,
        ty: MirType,
    ) -> Result<Val, LowerError> {
        if let Some(compare) = compare_op(op) {
            // A comparison of two binary32 values stays in binary32; any other
            // pair compares in binary64, where a binary32 value is exact.
            let (a, b) = if a.carrier == Carrier::F32 && b.carrier == Carrier::F32 {
                (a.expr, b.expr)
            } else {
                (self.coerce(a, Carrier::F64)?, self.coerce(b, Carrier::F64)?)
            };
            return Ok(Val {
                expr: Expr::compare(compare, a, b),
                carrier: Carrier::Bool,
            });
        }
        if op == MirBinOp::Mod {
            return self.float_remainder(a, b, ty);
        }
        let arith = match op {
            MirBinOp::Add => ArithOp::Add,
            MirBinOp::Sub => ArithOp::Sub,
            MirBinOp::Mul => ArithOp::Mul,
            MirBinOp::Div => ArithOp::Div,
            other => return Err(not_yet(format!("the float operation {other:?}"))),
        };
        // A `f32`, `f16`, or `bf16` result is computed in binary32 from
        // binary32 operands (and half-float results round via `round_result`);
        // the rest is binary64.
        let target =
            if rounds_f32(self.types(), ty) || half_float_format(self.types(), ty).is_some() {
                Carrier::F32
            } else {
                Carrier::F64
            };
        let a = self.coerce(a, target)?;
        let b = self.coerce(b, target)?;
        self.round_result(
            Val {
                expr: Expr::arith(arith, a, b),
                carrier: target,
            },
            ty,
        )
    }

    /// The float remainder takes the divisor's sign: the `fmod` of the
    /// binary64 operands (rounded to binary32 first when the result is `f32`),
    /// where a zero takes the divisor's sign and a remainder on the other side of
    /// zero from the divisor shifts by the divisor once. The correction add stays
    /// in binary64; a narrow result rounds at the end.
    ///
    /// On a target without binary64 a narrow result is computed in binary32,
    /// which gives the same bits: `fmod` of two binary32 values is exact (its
    /// result is a multiple of the operands' least unit no larger than either,
    /// so it fits binary32), every comparison and select is exact, and the one
    /// correction add of two binary32 values rounds to binary32 the same
    /// whether it is computed in binary64 and rounded again or computed once
    /// (53 >= 2 * 24 + 2: the double rounding of a sum, difference, product,
    /// quotient or root is innocuous).
    fn float_remainder(&mut self, a: Val, b: Val, ty: MirType) -> Result<Val, LowerError> {
        let narrow = rounds_f32(self.types(), ty) || half_float_format(self.types(), ty).is_some();
        let width = if narrow && !self.bindings().policy.float64 {
            Carrier::F32
        } else {
            Carrier::F64
        };
        let a = self.widen_for_remainder(a, narrow, width)?;
        let b = self.widen_for_remainder(b, narrow, width)?;
        let zero = self.zero_of(width);
        let rest = self.bind(Val {
            expr: Expr::Math {
                func: MathFn::Fmod,
                args: vec![a.expr, b.expr.clone()],
            },
            carrier: width,
        });
        // A zero remainder implies a finite nonzero divisor, so its sign is
        // `b < 0`.
        let negative_zero = Expr::Const(Constant::Float {
            ty: width.scalar(),
            value: -0.0,
        });
        let signed_zero = expr::select(
            expr::lt(b.expr.clone(), zero.clone()),
            negative_zero,
            zero.clone(),
        );
        let differ = expr::ne(
            expr::lt(rest.expr.clone(), zero.clone()),
            expr::lt(b.expr.clone(), zero.clone()),
        );
        let shifted = expr::add(rest.expr.clone(), b.expr);
        let adjusted = expr::select(differ, shifted, rest.expr.clone());
        let result = Val {
            expr: expr::select(expr::eq(rest.expr, zero), signed_zero, adjusted),
            carrier: width,
        };
        self.round_result(result, ty)
    }

    fn widen_for_remainder(
        &mut self,
        value: Val,
        narrow: bool,
        width: Carrier,
    ) -> Result<Val, LowerError> {
        let value = if narrow {
            Val {
                expr: self.coerce(value, Carrier::F32)?,
                carrier: Carrier::F32,
            }
        } else {
            value
        };
        let value = Val {
            expr: self.coerce(value, width)?,
            carrier: width,
        };
        Ok(self.bind(value))
    }
}
