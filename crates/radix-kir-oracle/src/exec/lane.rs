//! Single-lane execution context, memory loads/stores, variable bindings, and
//! direct expression evaluation.

use super::ops::{
    access_stop, arith, compare, eval_arith_checked, eval_bitcast, eval_const, eval_convert,
    eval_decimal, eval_dot, eval_extract, eval_float_from_bits, eval_float_to_bits, eval_fma,
    eval_int_dot_words, eval_mul_hi_ints, eval_overflows_ints, eval_word_ints, fit, i32_word, math,
    reference_float, reference_float_f64, u32_word, unary,
};
use super::stmt_frame::{BindingFrame, StoreFrame};
use super::unsupported::not_yet;
use super::{FaultKind, Flow, OracleError, Stop};
use crate::memory::{Buffer, Memory, Value};
use radix_kir::ir::{
    ArithOp, AtomicOp, Axis, CompareOp, Constant, Expr, Place, Scope, Stmt, StorePolicy,
    StorePolicyKind, UnaryOp, VarId,
};
use radix_kir::param::{ConstantSlot, Param, constant_slot_offset};
use radix_kir::semantics::{self, NumericError};
use radix_kir::types::{AccessWidth, ElemType, ScalarType, Type};
use radix_kir::{NamedExtents, Size};
use std::collections::BTreeMap;

pub(super) struct Lane<'a> {
    pub(super) kernel_params: &'a [Param],
    pub(super) memory: &'a mut Memory,
    pub(super) bindings: &'a NamedExtents,
    pub(super) thread: [u64; 3],
    pub(super) group: [u64; 3],
    pub(super) workgroup: [u64; 3],
    pub(super) vars: &'a mut BTreeMap<VarId, Value>,
    pub(super) var_types: &'a mut BTreeMap<VarId, Type>,
    pub(super) private: &'a mut Memory,
    pub(super) shared: &'a mut Memory,
    pub(super) scratch: &'a mut Memory,
    pub(super) steps: &'a mut u64,
    pub(super) step_limit: u64,
    /// Reference mode: float arithmetic in `f64`, float buffers in the shadow.
    pub(super) reference: bool,
    pub(super) legalized: bool,
}

/// The atomic extremum join: `greater` picks the larger of `held` and `next`.
/// A NaN `next` never takes the cell and a NaN `held` always loses it, the
/// fold's extremum rule (`float_extremum_takes`).
fn extremum(greater: bool, held: &Value, next: Value) -> Result<Value, Stop> {
    let takes = match (held, &next) {
        (Value::Int(held), Value::Int(next)) => {
            if greater {
                next > held
            } else {
                next < held
            }
        }
        (
            Value::Bits {
                value: held,
                width: a,
            },
            Value::Bits {
                value: next,
                width: b,
            },
        ) if a == b => {
            if greater {
                next > held
            } else {
                next < held
            }
        }
        (Value::F32(held), Value::F32(next)) => {
            !next.is_nan() && (held.is_nan() || if greater { next > held } else { next < held })
        }
        (Value::F64(held), Value::F64(next)) => {
            !next.is_nan() && (held.is_nan() || if greater { next > held } else { next < held })
        }
        (held, next) => {
            return Err(mismatch(format!(
                "an atomic extremum of {} and {}",
                held.kind(),
                next.kind()
            )));
        }
    };
    Ok(if takes { next } else { held.clone() })
}

pub(super) fn same_values(a: &[Value], b: &[Value]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| match (a, b) {
            (Value::F32(a), Value::F32(b)) => a.to_bits() == b.to_bits(),
            (Value::F64(a), Value::F64(b)) => a.to_bits() == b.to_bits(),
            (Value::Vector(a), Value::Vector(b)) => same_values(a, b),
            _ => a == b,
        })
}

pub(super) fn mismatch(context: impl Into<String>) -> Stop {
    Stop::Error(OracleError::TypeMismatch {
        context: context.into(),
    })
}

pub(super) fn int_of(value: &Value, context: &str) -> Result<i128, Stop> {
    match value {
        Value::Int(x) => Ok(*x),
        other => Err(mismatch(format!(
            "{context} needs an integer, got {}",
            other.kind()
        ))),
    }
}

pub(super) fn bool_of(value: &Value, context: &str) -> Result<bool, Stop> {
    match value {
        Value::Bool(x) => Ok(*x),
        other => Err(mismatch(format!(
            "{context} needs a bool, got {}",
            other.kind()
        ))),
    }
}

pub(super) fn axis_of(shape: [u64; 3], axis: Axis) -> Value {
    Value::Int(i128::from(shape[axis.index()]))
}

impl Lane<'_> {
    pub(super) fn tick(&mut self) -> Result<(), Stop> {
        *self.steps += 1;
        if *self.steps > self.step_limit {
            return Err(Stop::Error(OracleError::StepLimit {
                limit: self.step_limit,
            }));
        }
        Ok(())
    }

    pub(super) fn size(&self, size: &Size) -> Result<u64, Stop> {
        size.eval(self.bindings)
            .map_err(|error| Stop::Error(OracleError::Size(error)))
    }

    pub(super) fn stmt(&mut self, stmt: &Stmt) -> Result<Flow, Stop> {
        self.tick()?;
        match stmt {
            Stmt::Let { var, value } => self.bind_value(*var, value, false)?,
            Stmt::Var { var, ty } => {
                if !matches!(ty, Type::Scalar(_) | Type::Decimal128) {
                    return Err(Stop::Error(not_yet("non-scalar local variables")));
                }
                self.vars.remove(var);
                self.var_types.insert(*var, ty.clone());
            }
            Stmt::Assign { var, value } => self.bind_value(*var, value, true)?,
            Stmt::Store {
                target,
                value,
                width,
                policy,
                align: _,
            } => self.store(target, value, *width, *policy)?,
            Stmt::If { .. } | Stmt::For { .. } | Stmt::Loop { .. } => {
                return Err(mismatch(
                    "structured control must execute at workgroup scope",
                ));
            }
            Stmt::Break => return Ok(Flow::Break),
            Stmt::Return => return Ok(Flow::Return),
            Stmt::Fold(fold) => self.fold(fold)?,
            Stmt::Fault(record) => {
                let detail = record.detail.as_ref().map(|d| self.eval(d)).transpose()?;
                return Err(Stop::Fault(FaultKind::Explicit {
                    code: record.code,
                    detail,
                }));
            }
            Stmt::Atomic {
                op,
                target,
                value,
                expected,
                result,
                ..
            } => {
                let index = int_of(&self.eval(target.index())?, "an atomic index")?;
                let value = self.eval(value)?;
                let expected = expected
                    .as_ref()
                    .map(|expected| self.eval(expected))
                    .transpose()?;
                let old = self.atomic_rmw(*op, target, index, value, expected)?;
                if let Some(var) = result {
                    self.vars.insert(*var, old);
                }
            }
            // The sequential memory model already exposes prior writes; a
            // fence adds no ordering to it. It is not a workgroup barrier.
            Stmt::Fence {
                scope: Scope::Device,
                ..
            } => {}
            Stmt::Barrier
            | Stmt::Fence { .. }
            | Stmt::Scan(_)
            | Stmt::FragFill { .. }
            | Stmt::FragLoad { .. }
            | Stmt::FragStore { .. }
            | Stmt::TileMma { .. }
            | Stmt::Matmul2d { .. } => {
                return Err(Stop::Error(OracleError::Unsupported {
                    constructs: vec!["a construct refused up front".into()],
                }));
            }
        }
        Ok(Flow::Next)
    }

    /// An atomic read-modify-write of the one element at `index`: read the old
    /// value, combine, write back, and return the old value. A stage's
    /// workgroups run in launch order and a lane's statement completes before
    /// the next lane's, so this serial order is the interleaving a device may
    /// take; scope and order need no extra effect beyond it.
    pub(super) fn atomic_rmw(
        &mut self,
        op: AtomicOp,
        target: &Place,
        index: i128,
        value: Value,
        expected: Option<Value>,
    ) -> Result<Value, Stop> {
        let name = target.name().to_owned();
        let old = {
            let memory = self.space(target);
            let buffer = memory
                .buffer(&name)
                .ok_or_else(|| Stop::Error(OracleError::UnknownBuffer(name.clone())))?;
            if matches!(target, Place::Buffer { .. }) && self.buffer_elem(&name)? != buffer.elem() {
                return Err(mismatch(format!(
                    "buffer `{name}` has the wrong element type"
                )));
            }
            check_initialized(memory, target, &name, index, AccessWidth::W1)?;
            if self.reference
                && let Some(cells) = memory.references.get(&name)
            {
                usize::try_from(index)
                    .ok()
                    .and_then(|i| cells.get(i))
                    .map(|x| Value::F64(*x))
                    .ok_or_else(|| {
                        Stop::Error(OracleError::OutOfBounds {
                            buffer: name.clone(),
                            index,
                            len: cells.len(),
                        })
                    })?
            } else {
                buffer
                    .read(index)
                    .map_err(|error| access_stop(&name, error, StorePolicy::Plain, "atomic"))?
            }
        };
        let write = match op {
            AtomicOp::Add => Some(arith(ArithOp::Add, old.clone(), value)?),
            AtomicOp::Min => Some(extremum(false, &old, value)?),
            AtomicOp::Max => Some(extremum(true, &old, value)?),
            AtomicOp::And => Some(arith(ArithOp::BitAnd, old.clone(), value)?),
            AtomicOp::Or => Some(arith(ArithOp::BitOr, old.clone(), value)?),
            AtomicOp::Xor => Some(arith(ArithOp::BitXor, old.clone(), value)?),
            AtomicOp::Exchange => Some(value),
            AtomicOp::CompareExchange => {
                let expected = expected
                    .ok_or_else(|| mismatch("a compare-exchange without an expected value"))?;
                if compare(CompareOp::Eq, &old, &expected)? {
                    Some(value)
                } else {
                    None
                }
            }
        };
        if let Some(new) = write {
            self.store_value(target, index, new, AccessWidth::W1, StorePolicy::Plain)?;
        }
        Ok(old)
    }

    fn bind_value(&mut self, var: VarId, value: &Expr, assign: bool) -> Result<(), Stop> {
        let mut frame = Some(BindingFrame::Eval { var, value, assign });
        while let Some(current) = frame {
            frame = current.step(self)?;
        }
        Ok(())
    }

    pub(super) fn assign_value(&mut self, var: VarId, value: Value) -> Result<(), Stop> {
        let Some(ty) = self.var_types.get(&var).cloned() else {
            return Err(Stop::Error(OracleError::UndefinedVariable(var)));
        };
        let stored = match ty {
            Type::Decimal128 => match value {
                Value::Decimal(_) => value,
                other => {
                    return Err(mismatch(format!(
                        "assignment of {} into decimal128",
                        other.kind()
                    )));
                }
            },
            Type::Scalar(scalar) => {
                if self.reference && scalar.is_float() {
                    reference_float(&value, "assignment")?
                } else {
                    fit(&value, scalar, StorePolicy::Plain, "assignment")?
                }
            }
            _ => {
                return Err(Stop::Error(not_yet("non-scalar local variables")));
            }
        };
        self.vars.insert(var, stored);
        Ok(())
    }

    fn buffer_elem(&self, name: &str) -> Result<ScalarType, Stop> {
        let declared = self.kernel_params.iter().find_map(|param| match param {
            Param::Buffer { name: n, elem, .. } if n == name => Some(elem),
            _ => None,
        });
        match declared {
            Some(ElemType::Value(Type::Scalar(ty))) => Ok(*ty),
            _ => Err(Stop::Error(OracleError::UnknownBuffer(name.to_owned()))),
        }
    }

    fn space(&self, place: &Place) -> &Memory {
        match place {
            Place::Buffer { .. } => self.memory,
            Place::Shared { .. } => self.shared,
            Place::Private { .. } => self.private,
            Place::Scratch { .. } => self.scratch,
        }
    }

    fn space_mut(&mut self, place: &Place) -> &mut Memory {
        match place {
            Place::Buffer { .. } => self.memory,
            Place::Shared { .. } => self.shared,
            Place::Private { .. } => self.private,
            Place::Scratch { .. } => self.scratch,
        }
    }

    fn store(
        &mut self,
        target: &Place,
        value: &Expr,
        width: AccessWidth,
        policy: StorePolicy,
    ) -> Result<(), Stop> {
        let mut frame = Some(StoreFrame::Index {
            target,
            value,
            width,
            policy,
        });
        while let Some(current) = frame {
            frame = current.step(self)?;
        }
        Ok(())
    }

    /// Store an already evaluated `value` at `index`.
    pub(super) fn store_value(
        &mut self,
        target: &Place,
        index: i128,
        value: Value,
        width: AccessWidth,
        policy: StorePolicy,
    ) -> Result<(), Stop> {
        let name = target.name().to_owned();
        let bound = self
            .space(target)
            .buffer(&name)
            .ok_or_else(|| Stop::Error(OracleError::UnknownBuffer(name.clone())))?
            .elem();
        if matches!(target, Place::Buffer { .. }) && self.buffer_elem(&name)? != bound {
            return Err(mismatch(format!(
                "buffer `{name}` has the wrong element type"
            )));
        }
        let shadowed = self.reference && self.space(target).references.contains_key(&name);
        let lanes = unpack_store_lanes(width, value)?;
        for (offset, lane) in lanes.iter().enumerate() {
            let at = index + offset as i128;
            if shadowed {
                self.store_shadowed_lane(target, &name, bound, at, lane, policy)?;
            } else {
                self.store_buffer_lane(target, &name, at, lane, policy)?;
            }
        }
        Ok(())
    }

    fn store_shadowed_lane(
        &mut self,
        target: &Place,
        name: &str,
        bound: ScalarType,
        at: i128,
        lane: &Value,
        policy: StorePolicy,
    ) -> Result<(), Stop> {
        let x = reference_float_f64(lane, "a store")?;
        let slot_index = {
            let cells = self
                .space_mut(target)
                .references
                .get_mut(name)
                .ok_or_else(|| Stop::Error(OracleError::UnknownBuffer(name.to_owned())))?;
            let len = cells.len();
            let slot_index = usize::try_from(at)
                .ok()
                .filter(|&i| i < len)
                .ok_or_else(|| {
                    Stop::Error(OracleError::OutOfBounds {
                        buffer: name.to_owned(),
                        index: at,
                        len,
                    })
                })?;
            match policy.kind() {
                StorePolicyKind::Trapping if !x.is_finite() => {
                    return Err(Stop::Fault(FaultKind::Trap(NumericError::NonFinite {
                        to: bound,
                    })));
                }
                StorePolicyKind::Wrapping => {
                    return Err(Stop::Error(OracleError::Numeric {
                        context: format!("store into `{name}`"),
                        // language: a float cell follows its container, so wrapping has no meaning
                        error: NumericError::Unsupported {
                            what: "a wrapping store into a float cell",
                        },
                    }));
                }
                _ => cells[slot_index] = x,
            }
            slot_index
        };
        self.mark_initialized(target, name, slot_index);
        Ok(())
    }

    fn store_buffer_lane(
        &mut self,
        target: &Place,
        name: &str,
        at: i128,
        lane: &Value,
        policy: StorePolicy,
    ) -> Result<(), Stop> {
        let buffer = self
            .space_mut(target)
            .buffers
            .get_mut(name)
            .ok_or_else(|| Stop::Error(OracleError::UnknownBuffer(name.to_owned())))?;
        if let Err(error) = buffer.write(at, lane, policy) {
            return Err(access_stop(name, error, policy, "store"));
        }
        if let Ok(slot_index) = usize::try_from(at) {
            self.mark_initialized(target, name, slot_index);
        }
        Ok(())
    }

    fn mark_initialized(&mut self, target: &Place, name: &str, slot_index: usize) {
        if let Some(cell) = self
            .space_mut(target)
            .initialized
            .get_mut(name)
            .and_then(|cells| cells.get_mut(slot_index))
        {
            *cell = true;
        }
    }

    fn constant_pair(&self, slot: &ConstantSlot) -> Result<Option<(u64, u64)>, Stop> {
        let Some((name, slots, index)) = self.kernel_params.iter().find_map(|param| {
            if let Param::Constants { name, slots } = param {
                slots
                    .iter()
                    .position(|candidate| candidate == slot)
                    .map(|index| (name, slots, index))
            } else {
                None
            }
        }) else {
            return Ok(None);
        };
        let Some(bytes) = self.memory.constant_blocks.get(name) else {
            return Ok(None);
        };
        let offset = constant_slot_offset(slots, index).ok_or_else(|| {
            Stop::Error(OracleError::TypeMismatch {
                context: "constants offset overflow".into(),
            })
        })? as usize;
        let short = || {
            Stop::Error(OracleError::TypeMismatch {
                context: format!("constants block `{name}` is shorter than slot offset {offset}"),
            })
        };
        let words = bytes
            .get(offset..offset + slot.size() as usize)
            .ok_or_else(short)?;
        let pair = match slot {
            ConstantSlot::Window(_) => {
                let read = |at: usize| {
                    words[at..at + 4]
                        .try_into()
                        .ok()
                        .map(u32::from_le_bytes)
                        .map(u64::from)
                        .ok_or_else(short)
                };
                (read(0)?, read(4)?)
            }
            ConstantSlot::SlabOrigin { .. } => {
                let read = |at: usize| {
                    words[at..at + 8]
                        .try_into()
                        .ok()
                        .map(u64::from_le_bytes)
                        .ok_or_else(short)
                };
                (read(0)?, read(8)?)
            }
        };
        Ok(Some(pair))
    }

    /// Legalized integer carrier for an arithmetic expression, if checked.
    pub(super) fn arith_carrier(&self, op: ArithOp, expr: &Expr) -> Option<ScalarType> {
        // A ring operation is modular by definition: its result is a 64-bit
        // word, so a signed value out of the carrier's range is not a carrier
        // overflow.
        if !self.legalized
            || matches!(
                op,
                ArithOp::WrapAdd | ArithOp::WrapSub | ArithOp::WrapMul | ArithOp::WrapShl
            )
        {
            return None;
        }
        self.scalar_of_expr(expr)
            .filter(|ty| semantics::integer_range(*ty).is_some())
    }

    fn scalar_of_expr(&self, expr: &Expr) -> Option<ScalarType> {
        match expr {
            Expr::Const(Constant::Int { ty, .. } | Constant::Float { ty, .. }) => Some(*ty),
            Expr::Const(Constant::Bool(_)) => Some(ScalarType::Bool),
            Expr::Var(v) => self.var_types.get(v).and_then(|t| {
                if let Type::Scalar(s) = t {
                    Some(*s)
                } else {
                    None
                }
            }),
            Expr::Convert { to, .. } | Expr::Bitcast { to, .. } => Some(*to),
            Expr::Arith(ArithOp::Div, a, b)
                if self.scalar_of_expr(a) == Some(ScalarType::I32)
                    && self.scalar_of_expr(b) == Some(ScalarType::I32) =>
            {
                Some(ScalarType::I64)
            }
            Expr::Arith(_, a, _) => self.scalar_of_expr(a),
            Expr::Word { carrier, .. } => Some(*carrier),
            Expr::Select { then, .. } => self.scalar_of_expr(then),
            Expr::Unary(UnaryOp::Neg, a)
                if matches!(
                    self.scalar_of_expr(a),
                    Some(
                        ScalarType::I8
                            | ScalarType::I16
                            | ScalarType::I32
                            | ScalarType::U8
                            | ScalarType::U16
                            | ScalarType::U32
                    )
                ) =>
            {
                Some(ScalarType::I64)
            }
            Expr::Unary(_, a) => self.scalar_of_expr(a),
            Expr::ScalarOf(name) => self.kernel_params.iter().find_map(|p| {
                if let Param::Scalar {
                    name: n,
                    ty: Type::Scalar(s),
                } = p
                {
                    (name == n).then_some(*s)
                } else {
                    None
                }
            }),
            Expr::Load { from, .. } => self.kernel_params.iter().find_map(|p| {
                if let Param::Buffer {
                    name,
                    elem: ElemType::Value(Type::Scalar(s)),
                    ..
                } = p
                {
                    (name == from.name()).then_some(*s)
                } else {
                    None
                }
            }),
            Expr::FloatFromBits { .. } => Some(ScalarType::F32),
            Expr::FloatToBits { .. } => Some(ScalarType::U32),
            Expr::ThreadId(_)
            | Expr::GroupId(_)
            | Expr::GroupSize(_)
            | Expr::SubgroupLane
            | Expr::SubgroupWidth
            | Expr::ExtentOf { .. } => Some(ScalarType::U32),
            _ => None,
        }
    }

    pub(super) fn eval_var(&self, var: VarId) -> Result<Value, Stop> {
        self.vars
            .get(&var)
            .cloned()
            .ok_or(Stop::Error(OracleError::UndefinedVariable(var)))
    }

    pub(super) fn eval_scalar_of(&self, name: &str) -> Result<Value, Stop> {
        let value = self
            .memory
            .scalars
            .get(name)
            .cloned()
            .ok_or_else(|| Stop::Error(OracleError::MissingScalar(name.to_owned())))?;
        Ok(match value {
            Value::F32(x) if self.reference => Value::F64(f64::from(x)),
            other => other,
        })
    }

    pub(super) fn eval_field_of(&self, param: &str, field: &str) -> Result<Value, Stop> {
        let (offset, ty) = self
            .kernel_params
            .iter()
            .find_map(|p| match p {
                Param::Scalar {
                    name,
                    ty: Type::Record(record),
                } if name == param => record
                    .fields
                    .iter()
                    .find(|f| f.name == field)
                    .map(|f| (f.offset as usize, f.ty.clone())),
                _ => None,
            })
            .ok_or_else(|| Stop::Error(OracleError::MissingScalar(format!("{param}.{field}"))))?;
        let Type::Scalar(ty) = ty else {
            return Err(mismatch("a record field that is not a scalar"));
        };
        let bytes = self
            .memory
            .records
            .get(param)
            .ok_or_else(|| Stop::Error(OracleError::MissingScalar(param.to_owned())))?;
        let end = offset + ty.size_bytes() as usize;
        let part = bytes
            .get(offset..end)
            .ok_or_else(|| mismatch("a record field outside the bound bytes"))?;
        let value = Buffer::from_bytes(ty, part.to_vec())
            .read(0)
            .map_err(|_| mismatch("a record field of a type the oracle does not read"))?;
        Ok(match value {
            Value::F32(x) if self.reference => Value::F64(f64::from(x)),
            other => other,
        })
    }

    pub(super) fn eval_extent_of(&self, buffer: &str, axis: u8) -> Result<Value, Stop> {
        self.memory
            .extents
            .get(&(buffer.to_owned(), axis))
            .map(|value| Value::Int(i128::from(*value)))
            .ok_or_else(|| {
                Stop::Error(OracleError::MissingExtent {
                    buffer: buffer.to_owned(),
                    axis,
                })
            })
    }

    pub(super) fn eval_range_of(&self, name: &str) -> Result<Value, Stop> {
        let value = self
            .constant_pair(&ConstantSlot::Window(name.to_owned()))?
            .or_else(|| {
                self.memory
                    .ranges
                    .get(name)
                    .map(|&(first, end)| (u64::from(first), u64::from(end)))
            })
            .unwrap_or((0, u64::from(u32::MAX)));
        Ok(Value::Vector(vec![
            Value::Int(i128::from(value.0)),
            Value::Int(i128::from(value.1)),
        ]))
    }

    pub(super) fn eval_slab_origin_of(&self, buffer: &str) -> Result<Value, Stop> {
        let value = self
            .constant_pair(&ConstantSlot::SlabOrigin {
                buffer: buffer.to_owned(),
            })?
            .or_else(|| self.memory.slab_origins.get(buffer).copied())
            .unwrap_or((0, 0));
        Ok(Value::Vector(vec![
            Value::Int(i128::from(value.0)),
            Value::Int(i128::from(value.1)),
        ]))
    }

    pub(super) fn eval_load(
        &self,
        from: &Place,
        index: i128,
        width: AccessWidth,
    ) -> Result<Value, Stop> {
        let name = from.name();
        let memory = self.space(from);
        let buffer = memory
            .buffer(name)
            .ok_or_else(|| Stop::Error(OracleError::UnknownBuffer(name.to_owned())))?;
        if matches!(from, Place::Buffer { .. }) && self.buffer_elem(name)? != buffer.elem() {
            return Err(mismatch(format!(
                "buffer `{name}` has the wrong element type"
            )));
        }
        check_initialized(memory, from, name, index, width)?;
        if self.reference
            && let Some(cells) = memory.references.get(name)
        {
            return read_lanes(index, width, |at| {
                usize::try_from(at)
                    .ok()
                    .and_then(|i| cells.get(i))
                    .map(|x| Value::F64(*x))
                    .ok_or_else(|| {
                        Stop::Error(OracleError::OutOfBounds {
                            buffer: name.to_owned(),
                            index: at,
                            len: cells.len(),
                        })
                    })
            });
        }
        read_lanes(index, width, |at| {
            buffer
                .read(at)
                .map_err(|error| access_stop(name, error, StorePolicy::Plain, "load"))
        })
    }

    pub(super) fn eval_packed_load(
        &self,
        from: &Place,
        offset: i128,
        width: AccessWidth,
    ) -> Result<Value, Stop> {
        let name = from.name();
        let buffer = self
            .memory
            .buffer(name)
            .ok_or_else(|| Stop::Error(OracleError::UnknownBuffer(name.to_owned())))?;
        let out_of_bounds = |index: i128| {
            Stop::Error(OracleError::OutOfBounds {
                buffer: name.to_owned(),
                index,
                len: buffer.bytes().len(),
            })
        };
        let offset = u64::try_from(offset).map_err(|_| out_of_bounds(offset))?;
        let word = semantics::packed_load(buffer.bytes(), offset, width.lanes())
            .ok_or_else(|| out_of_bounds(i128::from(offset) + i128::from(width.lanes()) - 1))?;
        Ok(Value::Int(i128::from(word)))
    }

    pub(super) fn eval(&mut self, expr: &Expr) -> Result<Value, Stop> {
        match expr {
            Expr::Const(constant) => Ok(eval_const(constant, self.reference)),
            Expr::Var(var) => self.eval_var(*var),
            Expr::ScalarOf(name) => self.eval_scalar_of(name),
            Expr::FieldOf { param, field } => self.eval_field_of(param, field),
            Expr::Unary(op, a) => unary(*op, self.eval(a)?),
            Expr::Arith(op, a, b) => self.eval_arith(expr, *op, a, b),
            Expr::Fma(a, b, c) => eval_fma(self.eval(a)?, self.eval(b)?, self.eval(c)?),
            Expr::Compare(op, a, b) => {
                let (a, b) = (self.eval(a)?, self.eval(b)?);
                compare(*op, &a, &b).map(Value::Bool)
            }
            Expr::Select {
                cond,
                then,
                otherwise,
            } => {
                let cond = self.eval(cond)?;
                if bool_of(&cond, "a select condition")? {
                    self.eval(then)
                } else {
                    self.eval(otherwise)
                }
            }
            Expr::Convert {
                value,
                to,
                policy,
                rounding,
            } => {
                let value = self.eval(value)?;
                eval_convert(&value, *to, *policy, *rounding, self.reference)
            }
            Expr::Math { func, args } => {
                let args = args
                    .iter()
                    .map(|arg| self.eval(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                math(*func, &args)
            }
            Expr::Load { from, width, .. } => {
                let index = self.eval(from.index())?;
                let index = int_of(&index, "a load index")?;
                self.eval_load(from, index, *width)
            }
            Expr::PackedLoad { from, width, .. } => {
                let index = self.eval(from.index())?;
                let offset = int_of(&index, "a packed load offset")?;
                self.eval_packed_load(from, offset, *width)
            }
            Expr::IntDot {
                a,
                b,
                acc,
                a_signed,
                b_signed,
            } => {
                let a = u32_word(&self.eval(a)?, "an signed dot operand")?;
                let b = u32_word(&self.eval(b)?, "an signed dot operand")?;
                let acc = i32_word(&self.eval(acc)?, "an signed dot accumulator")?;
                Ok(eval_int_dot_words(a, b, acc, *a_signed, *b_signed))
            }
            Expr::Bitcast { value, to } => eval_bitcast(self.eval(value)?, *to, self.reference),
            Expr::FloatFromBits { bits, format } => {
                eval_float_from_bits(&self.eval(bits)?, *format, self.reference)
            }
            Expr::FloatToBits { value, format } => {
                eval_float_to_bits(self.eval(value)?, *format, self.reference)
            }
            Expr::Extract { vector, lane } => eval_extract(self.eval(vector)?, *lane),
            Expr::Pack { lanes } => {
                let evaluated = lanes
                    .iter()
                    .map(|lane| self.eval(lane))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Value::Vector(evaluated))
            }
            Expr::RangeOf(name) => self.eval_range_of(name),
            Expr::SlabOriginOf(buffer) => self.eval_slab_origin_of(buffer),
            Expr::ThreadId(axis) => Ok(axis_of(self.thread, *axis)),
            Expr::GroupId(axis) => Ok(axis_of(self.group, *axis)),
            Expr::GroupSize(axis) => Ok(axis_of(self.workgroup, *axis)),
            Expr::ExtentOf { buffer, axis } => self.eval_extent_of(buffer, *axis),
            Expr::Dot { a, b, .. } => eval_dot(self.eval(a)?, self.eval(b)?),
            Expr::MulHi(a, b) => {
                let x = int_of(&self.eval(a)?, "mul-hi")?;
                let y = int_of(&self.eval(b)?, "mul-hi")?;
                eval_mul_hi_ints(x, y)
            }
            Expr::Word { op, carrier, a, b } => {
                let x = int_of(&self.eval(a)?, "word")?;
                let y = int_of(&self.eval(b)?, "word")?;
                eval_word_ints(*op, *carrier, x, y)
            }
            Expr::Overflows { op, carrier, a, b } => {
                let x = int_of(&self.eval(a)?, "overflows")?;
                let y = int_of(&self.eval(b)?, "overflows")?;
                eval_overflows_ints(*op, *carrier, x, y)
            }
            Expr::Decimal { op, args } => {
                let evaluated = args
                    .iter()
                    .map(|arg| self.eval(arg))
                    .collect::<Result<Vec<_>, _>>()?;
                eval_decimal(*op, &evaluated)
            }
            Expr::SubgroupBroadcast { .. }
            | Expr::SubgroupShuffle { .. }
            | Expr::WorkgroupBroadcast { .. }
            | Expr::SubgroupLane
            | Expr::SubgroupWidth => Err(Stop::Error(OracleError::Unsupported {
                constructs: vec!["an expression refused up front".into()],
            })),
        }
    }

    fn eval_arith(&mut self, expr: &Expr, op: ArithOp, a: &Expr, b: &Expr) -> Result<Value, Stop> {
        // `&&` and `||` short-circuit, like the printed targets; every other
        // operator evaluates both.
        let carrier = self.arith_carrier(op, expr);
        let a = self.eval(a)?;
        match (op, &a) {
            (ArithOp::And, Value::Bool(false)) => return Ok(Value::Bool(false)),
            (ArithOp::Or, Value::Bool(true)) => return Ok(Value::Bool(true)),
            _ => {}
        }
        let b_value = self.eval(b)?;
        eval_arith_checked(op, a, b_value, carrier)
    }
}

fn unpack_store_lanes(width: AccessWidth, value: Value) -> Result<Vec<Value>, Stop> {
    match (width, value) {
        (AccessWidth::W1, value) => Ok(vec![value]),
        (_, Value::Vector(lanes)) if lanes.len() == width.lanes() as usize => Ok(lanes),
        (_, other) => Err(mismatch(format!(
            "a width-{} store needs a vector of that width, got {}",
            width.lanes(),
            other.kind()
        ))),
    }
}

fn check_initialized(
    memory: &Memory,
    from: &Place,
    name: &str,
    index: i128,
    width: AccessWidth,
) -> Result<(), Stop> {
    let Some(cells) = memory.initialized.get(name) else {
        return Ok(());
    };
    for offset in 0..width.lanes() {
        let at = index + i128::from(offset);
        if usize::try_from(at).ok().and_then(|i| cells.get(i)) == Some(&false) {
            return Err(Stop::Error(OracleError::Unsupported {
                constructs: vec![format!(
                    "uninitialized {} memory `{name}` at {at}",
                    from.space().name()
                )],
            }));
        }
    }
    Ok(())
}

fn read_lanes(
    index: i128,
    width: AccessWidth,
    read: impl Fn(i128) -> Result<Value, Stop>,
) -> Result<Value, Stop> {
    if width == AccessWidth::W1 {
        read(index)
    } else {
        (0..width.lanes())
            .map(|lane| read(index + i128::from(lane)))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Vector)
    }
}
